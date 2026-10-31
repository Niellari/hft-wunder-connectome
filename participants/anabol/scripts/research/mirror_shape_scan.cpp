#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/reader.h>

struct Acc { uint64_t n=0; double mean=0,m2=0; void add(double x){n++;double d=x-mean;mean+=d/n;m2+=d*(x-mean);} double var()const{return n?m2/n:NAN;} };
struct P2 {
 double p; uint64_t nobs=0; bool ready=false; double q[5]{},np[5]{},dn[5]{}; long long pos[5]{}; std::vector<double> init;
 P2():P2(.5){}
 explicit P2(double prob):p(prob),dn{0,prob/2,prob,(1+prob)/2,1}{init.reserve(5);}
 void add(double x){nobs++;if(!ready){init.push_back(x);if(init.size()==5){std::sort(init.begin(),init.end());for(int i=0;i<5;i++){q[i]=init[i];pos[i]=i+1;}np[0]=1;np[1]=1+2*p;np[2]=1+4*p;np[3]=3+2*p;np[4]=5;ready=true;}return;}
  int k;if(x<q[0]){q[0]=x;k=0;}else if(x>=q[4]){q[4]=x;k=3;}else{k=0;while(k<3&&x>=q[k+1])k++;}
  for(int i=k+1;i<5;i++)pos[i]++;for(int i=0;i<5;i++)np[i]+=dn[i];
  for(int i=1;i<=3;i++){double d=np[i]-pos[i];if((d>=1&&pos[i+1]-pos[i]>1)||(d<=-1&&pos[i-1]-pos[i]<-1)){int ds=d>0?1:-1;double qi=q[i]+ds/(double)(pos[i+1]-pos[i-1])*((pos[i]-pos[i-1]+ds)*(q[i+1]-q[i])/(pos[i+1]-pos[i])+(pos[i+1]-pos[i]-ds)*(q[i]-q[i-1])/(pos[i]-pos[i-1]));if(q[i-1]<qi&&qi<q[i+1])q[i]=qi;else q[i]+=ds*(q[i+ds]-q[i])/(pos[i+ds]-pos[i]);pos[i]+=ds;}}
 }
 double value()const{if(!nobs)return NAN;if(ready)return q[2];auto a=init;std::sort(a.begin(),a.end());double ix=.5*(a.size()-1);size_t lo=(size_t)ix,hi=std::min(lo+1,a.size()-1);return a[lo]+(ix-lo)*(a[hi]-a[lo]);}
};
struct Dist {double a,b,c;};
double quantile(std::vector<double> v,double p){if(v.empty())return NAN;std::sort(v.begin(),v.end());double x=p*(v.size()-1);size_t lo=(size_t)x,hi=std::min(lo+1,v.size()-1);return v[lo]+(x-lo)*(v[hi]-v[lo]);}
Dist dist(const std::vector<double>&v){return {quantile(v,.05),quantile(v,.5),quantile(v,.95)};}
struct Result {double S,W,D,C,R,Ds;bool d_ok=false,rs_ok=false,ds_ok=false;};
Result compare(const std::array<double,11>&b,const std::array<double,11>&a){
 double mb=0,ma=0;for(int i=0;i<11;i++){mb+=b[i];ma+=a[i];}mb/=11;ma/=11;
 double vb=0,va=0;for(int i=0;i<11;i++){double db=b[i]-mb,da=a[i]-ma;vb+=db*db;va+=da*da;}double sb=std::sqrt(vb/11),sa=std::sqrt(va/11),S=std::sqrt((sb*sb+sa*sa)/2);
 auto bs=b,as=a;std::sort(bs.begin(),bs.end());std::sort(as.begin(),as.end());double w=0,ds=0;
 if(sb>0&&sa>0)for(int i=0;i<11;i++){double rb=bs[i],ra=-as[10-i];w+=std::abs(rb-ra);double zb=(rb-mb)/sb,za=-(as[10-i]-ma)/sa;ds+=std::abs(zb-za);}else for(int i=0;i<11;i++)w+=std::abs(bs[i]+as[10-i]);
 w/=11;Result r{S,w,NAN,mb+ma,NAN,NAN,false,false,false};if(S>0){r.D=w/S;r.R=std::abs(sb-sa)/S;r.d_ok=r.rs_ok=true;}if(sb>0&&sa>0){r.Ds=ds/11;r.ds_ok=true;}return r;
}
#define CHECK(expr) do{auto _s=(expr);if(!_s.ok()){std::cerr<<#expr<<": "<<_s<<"\n";return 2;}}while(0)
int main(int argc,char**argv){if(argc!=2){std::cerr<<"usage: mirror_shape_scan train.parquet\n";return 2;}
 auto t0=std::chrono::steady_clock::now();auto f=arrow::io::ReadableFile::Open(argv[1]);if(!f.ok()){std::cerr<<f.status()<<"\n";return 2;}auto rr=parquet::arrow::OpenFile(*f,arrow::default_memory_pool());if(!rr.ok()){std::cerr<<rr.status()<<"\n";return 2;}auto reader=std::move(rr).ValueOrDie();if(reader->num_row_groups()!=10607){std::cerr<<"expected 10607 groups got "<<reader->num_row_groups()<<"\n";return 2;}std::shared_ptr<arrow::Schema>schema;CHECK(reader->GetSchema(&schema));
 std::array<int,44> ci{};std::array<std::string,44> names{};for(int inst=0;inst<2;inst++)for(int j=0;j<22;j++){int c=inst*22+j;names[c]="i"+std::to_string(inst)+"_p"+std::to_string(j);ci[c]=schema->GetFieldIndex(names[c]);if(ci[c]<0){std::cerr<<"missing "<<names[c]<<"\n";return 2;}}
 const int M=6;const char* mn[M]={"S","W1","D","center_mismatch_mB_plus_mA","relative_scale_mismatch","Dshape"};const double probs[3]={.05,.5,.95};Acc pooled[2][M];P2 streamq[2][M][3];for(int ii=0;ii<2;ii++)for(int jj=0;jj<M;jj++)for(int qq=0;qq<3;qq++)streamq[ii][jj][qq]=P2(probs[qq]);
 std::vector<double> seqq[2][M][3];Acc seqmeans[2][M];uint64_t invalid_rows[2]{},invalid_cells[2]{},valid_rows[2]{},zeroS[2]{},zeroStdA[2]{},zeroStdB[2]{},undefD[2]{},undefRel[2]{},undefDshape[2]{};
 uint64_t ctrl_rows[2]{},ctrl_bad[2]{},ctrl_zeroS[2]{},ctrl_undefDshape[2]{};std::vector<double> control_seq_diffs[2];
 std::cout<<"rowgroups=10607 rows_per_group=20000 columns=44 P2 pooled quantiles p05/median/p95 exact W1 per row; sequence quantiles exact\n"<<std::flush;
 for(int rg=0;rg<10607;rg++){
  auto rt=reader->ReadRowGroup(rg,std::vector<int>(ci.begin(),ci.end()));if(!rt.ok()){std::cerr<<"rowgroup="<<rg<<" "<<rt.status()<<"\n";return 2;}auto table=std::move(rt).ValueOrDie();if(table->num_rows()!=20000||table->num_columns()!=44){std::cerr<<"shape error rowgroup="<<rg<<"\n";return 2;}
  std::array<std::shared_ptr<arrow::FloatArray>,44>a;for(int c=0;c<44;c++){a[c]=std::dynamic_pointer_cast<arrow::FloatArray>(table->column(c)->chunk(0));if(!a[c]){std::cerr<<"not float column "<<names[c]<<"\n";return 2;}}
  std::vector<double> sv[2][M];for(int inst=0;inst<2;inst++)for(int m=0;m<M;m++)sv[inst][m].reserve(20000);Acc sc[2][M];Acc ctrlDiff[2];uint64_t seq_valid[2]{},seq_bad[2]{},seq_cellsbad[2]{},seq_zs[2]{},seq_zsb[2]{},seq_zsa[2]{},seq_ud[2]{},seq_ur[2]{},seq_uds[2]{},seq_ctrl_n[2]{},seq_ctrl_bad[2]{},seq_ctrl_zs[2]{},seq_ctrl_uds[2]{};
  auto load=[&](int inst,int row,std::array<double,11>&b,std::array<double,11>&a0,uint64_t&badcells){bool ok=true;int base=inst*22;for(int j=0;j<22;j++){int c=base+j;if(a[c]->IsNull(row)){badcells++;ok=false;continue;}double v=a[c]->Value(row);if(!std::isfinite(v)){badcells++;ok=false;continue;}if(j<11)b[j]=v;else a0[j-11]=v;}return ok;};
  for(int row=0;row<20000;row++)for(int inst=0;inst<2;inst++){
   std::array<double,11>b{},ask{};bool ok=load(inst,row,b,ask,seq_cellsbad[inst]);if(!ok){seq_bad[inst]++;continue;}seq_valid[inst]++;
   Result r=compare(b,ask);double vals[M]={r.S,r.W,r.D,r.C,r.R,r.Ds};bool valid[M]={true,true,r.d_ok,true,r.rs_ok,r.ds_ok};
   if(r.S==0)seq_zs[inst]++;double mb=0,ma=0;for(double v:b)mb+=v;for(double v:ask)ma+=v;if(mb==0){} // exact zero-center classification is not used as a denominator
   for(int j=0;j<11;j++){if(b[j]==mb/11){} }
   // Side standard deviations are counted from the exact comparison denominators.
   if(!r.ds_ok){seq_uds[inst]++;}
   // A zero side std is recoverable from W1 only indirectly; compute it explicitly.
   double bm=mb/11,am=ma/11,vb=0,va=0;for(int j=0;j<11;j++){vb+=(b[j]-bm)*(b[j]-bm);va+=(ask[j]-am)*(ask[j]-am);}if(vb==0)seq_zsb[inst]++;if(va==0)seq_zsa[inst]++;
   if(!r.d_ok)seq_ud[inst]++;if(!r.rs_ok)seq_ur[inst]++;
   for(int k=0;k<M;k++)if(valid[k]){sc[inst][k].add(vals[k]);sv[inst][k].push_back(vals[k]);pooled[inst][k].add(vals[k]);streamq[inst][k][0].add(vals[k]);streamq[inst][k][1].add(vals[k]);streamq[inst][k][2].add(vals[k]);}
   // Rough negative control: compare B(t) with -A(t+half-cycle), requiring both source rows fully valid.
   int shifted=(row+10000)%20000;std::array<double,11>bs2{},as2{};uint64_t dummy=0;bool shifted_ok=load(inst,shifted,bs2,as2,dummy);
   if(shifted_ok){Result c=compare(b,as2);if(c.d_ok&&r.d_ok){seq_ctrl_n[inst]++;ctrlDiff[inst].add(c.D-r.D);}else{if(!c.d_ok||!r.d_ok)seq_ctrl_zs[inst]++;}if(!c.ds_ok)seq_ctrl_uds[inst]++;}
   else seq_ctrl_bad[inst]++;
  }
  for(int inst=0;inst<2;inst++){
   invalid_rows[inst]+=seq_bad[inst];invalid_cells[inst]+=seq_cellsbad[inst];valid_rows[inst]+=seq_valid[inst];zeroS[inst]+=seq_zs[inst];zeroStdB[inst]+=seq_zsb[inst];zeroStdA[inst]+=seq_zsa[inst];undefD[inst]+=seq_ud[inst];undefRel[inst]+=seq_ur[inst];undefDshape[inst]+=seq_uds[inst];ctrl_rows[inst]+=seq_ctrl_n[inst];ctrl_bad[inst]+=seq_ctrl_bad[inst];ctrl_zeroS[inst]+=seq_ctrl_zs[inst];ctrl_undefDshape[inst]+=seq_ctrl_uds[inst];
   for(int k=0;k<M;k++)if(sc[inst][k].n){seqmeans[inst][k].add(sc[inst][k].mean);for(int q=0;q<3;q++)seqq[inst][k][q].push_back(quantile(sv[inst][k],probs[q]));}
   if(seq_ctrl_n[inst])control_seq_diffs[inst].push_back(ctrlDiff[inst].mean);
  }
  if((rg+1)%1000==0||rg==10606){std::cout<<"progress groups="<<rg+1<<" elapsed_seconds="<<std::fixed<<std::setprecision(1)<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()<<"\n"<<std::flush;}
 }
 std::cout<<std::setprecision(10)<<"\nSUMMARY elapsed_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()<<" pooled_quantile_method=P2 (Jain-Chlamtac), per_sequence_exact_linear_interpolation; invalid row policy=exclude instrument row if any of its 22 price fields is null/nonfinite; no epsilon\n";
 for(int inst=0;inst<2;inst++){
  std::cout<<"\nINSTRUMENT i"<<inst<<" valid_rows="<<valid_rows[inst]<<" invalid_rows="<<invalid_rows[inst]<<" invalid_cells="<<invalid_cells[inst]<<" sequences="<<seqmeans[inst][0].n<<" zero_S="<<zeroS[inst]<<" zero_stdB="<<zeroStdB[inst]<<" zero_stdA="<<zeroStdA[inst]<<" undefined_D="<<undefD[inst]<<" undefined_relative_scale="<<undefRel[inst]<<" undefined_Dshape="<<undefDshape[inst]<<"\n";
  for(int k=0;k<M;k++){
    auto q05=streamq[inst][k][0].value(),q50=streamq[inst][k][1].value(),q95=streamq[inst][k][2].value();const Acc&p=pooled[inst][k];
    std::cout<<mn[k]<<" pooled_row_weighted mean="<<p.mean<<" P2_q05="<<q05<<" P2_median="<<q50<<" P2_q95="<<q95<<" n="<<p.n<<" sequence_balanced_mean_of_seq_means="<<seqmeans[inst][k].mean<<" sequence_count="<<seqmeans[inst][k].n<<"\n";
    for(int q=0;q<3;q++){Dist d=dist(seqq[inst][k][q]);std::cout<<mn[k]<<" per_sequence_q"<<(q==0?"05":q==1?"50":"95")<<"_across_sequences q05="<<d.a<<" median="<<d.b<<" q95="<<d.c<<" n_seq="<<seqq[inst][k][q].size()<<"\n";}
  }
  Dist cd=dist(control_seq_diffs[inst]);double cm=0;for(double x:control_seq_diffs[inst])cm+=x;cm/=control_seq_diffs[inst].size();
  std::cout<<"cyclic_half_shift_control paired_D_control_minus_current sequence_mean="<<cm<<" q05="<<cd.a<<" median="<<cd.b<<" q95="<<cd.c<<" paired_sequences="<<control_seq_diffs[inst].size()<<" control_rows="<<ctrl_rows[inst]<<" control_invalid_rows="<<ctrl_bad[inst]<<" control_undefined_D_rows="<<ctrl_zeroS[inst]<<" control_undefined_Dshape_rows="<<ctrl_undefDshape[inst]<<" (rough descriptive negative control, no inference)\n";
 }
}
