#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/reader.h>

struct Acc {
  uint64_t n=0; double mean=0, m2=0, sum_abs=0, sum_sq=0;
  void add(double x) { ++n; double d=x-mean; mean+=d/n; m2+=d*(x-mean); sum_abs+=std::abs(x); sum_sq+=x*x; }
  double var() const { return n ? m2/n : NAN; }
  double sd() const { return std::sqrt(var()); }
};
struct Group {
  Acc m, s2, field;
  uint64_t rows=0, invalid_rows=0, invalid_cells=0, r_finite=0, r_00=0, r_nonzero0=0;
  std::array<uint64_t,5> r_le{};
  std::vector<double> seq_mu, seq_abs_mu, seq_sigma, seq_h, seq_abs_h, seq_rq05, seq_rq50, seq_rq95, seq_mean_abs_m, seq_rms_m;
  uint64_t seq_zero_sigma=0, seq_zero_mu_sigma=0, seq_nonzero_mu_zero_sigma=0, seq_no_finite_r=0;
};
double quantile(std::vector<double> v, double p) {
  if(v.empty()) return NAN; std::sort(v.begin(),v.end());
  double x=p*(v.size()-1); size_t lo=(size_t)x, hi=std::min(lo+1,v.size()-1);
  return v[lo]+(x-lo)*(v[hi]-v[lo]);
}
struct Dist { double q05,q50,q95; };
Dist dist(const std::vector<double>& v){return {quantile(v,.05),quantile(v,.50),quantile(v,.95)};}
#define CHECK_STATUS(expr) do { auto _s=(expr); if(!_s.ok()){std::cerr<<#expr<<": "<<_s<<"\n";return 2;} }while(0)
int main(int argc,char**argv){
 if(argc!=2){std::cerr<<"usage: full_side_price_scan train.parquet\n";return 2;}
 auto start=std::chrono::steady_clock::now();
 auto f=arrow::io::ReadableFile::Open(argv[1]); if(!f.ok()){std::cerr<<f.status()<<"\n";return 2;}
 auto rr=parquet::arrow::OpenFile(*f,arrow::default_memory_pool()); if(!rr.ok()){std::cerr<<rr.status()<<"\n";return 2;} auto reader=std::move(rr).ValueOrDie();
 if(reader->num_row_groups()!=10607){std::cerr<<"expected 10607 row groups, got "<<reader->num_row_groups()<<"\n";return 2;}
 std::shared_ptr<arrow::Schema> schema; CHECK_STATUS(reader->GetSchema(&schema));
 std::array<int,44> ci{}; std::array<std::string,44> cn{};
 for(int inst=0;inst<2;inst++) for(int j=0;j<22;j++){int c=inst*22+j; cn[c]="i"+std::to_string(inst)+"_p"+std::to_string(j); ci[c]=schema->GetFieldIndex(cn[c]); if(ci[c]<0){std::cerr<<"missing "<<cn[c]<<"\n";return 2;}}
 std::array<Group,4> gs; const double thresholds[5]={.05,.1,.25,.5,1.0};
 std::cout<<"rowgroups=10607 rows_per_group_expected=20000 selected_columns=44\n"<<std::flush;
 for(int rg=0;rg<10607;rg++){
   auto rt=reader->ReadRowGroup(rg,std::vector<int>(ci.begin(),ci.end())); if(!rt.ok()){std::cerr<<"row group "<<rg<<": "<<rt.status()<<"\n";return 2;} auto table=std::move(rt).ValueOrDie();
   if(table->num_rows()!=20000||table->num_columns()!=44){std::cerr<<"bad shape at rg "<<rg<<": "<<table->num_rows()<<"x"<<table->num_columns()<<"\n";return 2;}
   std::array<std::shared_ptr<arrow::FloatArray>,44> a;
   for(int c=0;c<44;c++){a[c]=std::dynamic_pointer_cast<arrow::FloatArray>(table->column(c)->chunk(0)); if(!a[c]){std::cerr<<"non-float32 column "<<cn[c]<<"\n";return 2;}}
   std::array<Acc,4> sm; std::array<std::vector<double>,4> rs; for(auto&v:rs)v.reserve(20000);
   std::array<uint64_t,4> invalid_rows{},invalid_cells{},r_00{},r_nonzero0{}; std::array<std::array<uint64_t,5>,4> r_le{};
   for(int row=0;row<20000;row++) for(int g=0;g<4;g++){
     int inst=g/2, half=g%2, first=inst*22+half*11; double sum=0; bool valid=true;
     for(int j=0;j<11;j++){int c=first+j; if(a[c]->IsNull(row)){invalid_cells[g]++;valid=false;continue;} double v=a[c]->Value(row); if(!std::isfinite(v)){invalid_cells[g]++;valid=false;} else sum+=v;}
     if(!valid){invalid_rows[g]++;continue;}
     double m=sum/11.0, ss=0; for(int j=0;j<11;j++){double d=(double)a[first+j]->Value(row)-m;ss+=d*d;} double s=std::sqrt(ss/11.0);
     sm[g].add(m); gs[g].m.add(m); gs[g].s2.add(s*s); gs[g].rows++;
     for(int j=0;j<11;j++)gs[g].field.add(a[first+j]->Value(row));
     if(s>0 && std::isfinite(s)){double r=std::abs(m)/s; if(std::isfinite(r)){rs[g].push_back(r);for(int k=0;k<5;k++)if(r<=thresholds[k])r_le[g][k]++;}}
     else if(s==0){if(m==0)r_00[g]++;else r_nonzero0[g]++;}
   }
   for(int g=0;g<4;g++){
     Group& z=gs[g]; z.invalid_rows+=invalid_rows[g];z.invalid_cells+=invalid_cells[g];z.r_00+=r_00[g];z.r_nonzero0+=r_nonzero0[g];
     for(int k=0;k<5;k++)z.r_le[k]+=r_le[g][k]; z.r_finite+=rs[g].size();
     if(sm[g].n){double mu=sm[g].mean,sigma=sm[g].sd();z.seq_mu.push_back(mu);z.seq_abs_mu.push_back(std::abs(mu));z.seq_sigma.push_back(sigma);z.seq_mean_abs_m.push_back(sm[g].sum_abs/sm[g].n);z.seq_rms_m.push_back(std::sqrt(sm[g].sum_sq/sm[g].n));
       if(sigma==0){z.seq_zero_sigma++;if(mu==0){z.seq_zero_mu_sigma++;}else{z.seq_nonzero_mu_zero_sigma++;}}
       else {double h=mu/sigma;if(std::isfinite(h)){z.seq_h.push_back(h);z.seq_abs_h.push_back(std::abs(h));}}
     }
     if(rs[g].empty()) z.seq_no_finite_r++;
     else {z.seq_rq05.push_back(quantile(rs[g],.05));z.seq_rq50.push_back(quantile(rs[g],.5));z.seq_rq95.push_back(quantile(rs[g],.95));}
   }
   if((rg+1)%1000==0||rg==10606){double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();std::cout<<"progress row_groups="<<rg+1<<" elapsed_seconds="<<std::fixed<<std::setprecision(1)<<sec<<"\n"<<std::flush;}
 }
 std::cout<<std::setprecision(10)<<"\nSUMMARY elapsed_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";
 const char* labels[4]={"i0_p0..10","i0_p11..21","i1_p0..10","i1_p11..21"};
 for(int g=0;g<4;g++){
   const Group& z=gs[g]; double em=z.m.mean, emabs=z.m.sum_abs/z.m.n, rms=std::sqrt(z.m.sum_sq/z.m.n); double scale=z.field.sd();
   double var_decomp=z.s2.mean+z.m.var();
   std::cout<<"\nGROUP "<<labels[g]<<" valid_rows="<<z.rows<<" invalid_rows="<<z.invalid_rows<<" invalid_cells="<<z.invalid_cells<<" sequences="<<z.seq_mu.size()<<"\n";
   std::cout<<"row_r_finite="<<z.r_finite<<" zero_over_zero="<<z.r_00<<" nonzero_over_zero="<<z.r_nonzero0<<"\n";
   for(int k=0;k<5;k++)std::cout<<"frac_r_le_"<<thresholds[k]<<"="<<z.r_le[k]<<"/"<<z.rows<<" (finite_ratio_denominator="<<z.r_finite<<")\n";
   std::cout<<"row_weighted pooled_field_mu="<<z.field.mean<<" pooled_field_pop_scale="<<scale<<" abs_mu_over_scale="<<std::abs(z.field.mean)/scale<<" E_row_m="<<em<<" E_row_abs_m="<<emabs<<" RMS_row_m="<<rms<<" cancellation_C="<<std::abs(em)/emabs<<"\n";
   std::cout<<"row_weighted Var(field)="<<z.field.var()<<" E_row(s^2)="<<z.s2.mean<<" Var_row(m)="<<z.m.var()<<" decomposition_sum="<<var_decomp<<" residual="<<z.field.var()-var_decomp<<"\n";
   auto show=[&](const char* name,const std::vector<double>&v){auto d=dist(v);std::cout<<name<<" q05="<<d.q05<<" median="<<d.q50<<" q95="<<d.q95<<" finite_n="<<v.size()<<"\n";};
   show("seq_signed_mu",z.seq_mu);show("seq_abs_mu",z.seq_abs_mu);show("seq_sigma_m",z.seq_sigma);show("seq_signed_h",z.seq_h);show("seq_abs_h",z.seq_abs_h);
   show("sequence_balanced_E_abs_m",z.seq_mean_abs_m);show("sequence_balanced_RMS_m",z.seq_rms_m);
   show("sequence_r_q05",z.seq_rq05);show("sequence_r_median",z.seq_rq50);show("sequence_r_q95",z.seq_rq95);
   std::cout<<"seq_sigma_zero="<<z.seq_zero_sigma<<" seq_0_over_0_h="<<z.seq_zero_mu_sigma<<" seq_nonzero_over_0_h="<<z.seq_nonzero_mu_zero_sigma<<" seq_without_finite_r="<<z.seq_no_finite_r<<"\n";
   std::cout<<"sequence_balanced E_mu="<<quantile(z.seq_mu,0.5)<<" (median seq mu above); avg_abs_mu="<<std::accumulate(z.seq_abs_mu.begin(),z.seq_abs_mu.end(),0.0)/z.seq_abs_mu.size()<<" avg_sigma="<<std::accumulate(z.seq_sigma.begin(),z.seq_sigma.end(),0.0)/z.seq_sigma.size()<<"\n";
   double seq_var=0,avg_seq_var=0,meanseq=std::accumulate(z.seq_mu.begin(),z.seq_mu.end(),0.0)/z.seq_mu.size(); for(int q=0;q<(int)z.seq_mu.size();q++){double d=z.seq_mu[q]-meanseq;seq_var+=d*d;avg_seq_var+=z.seq_sigma[q]*z.seq_sigma[q];}seq_var/=z.seq_mu.size();avg_seq_var/=z.seq_mu.size();std::cout<<"sequence_balanced Var(m) decomposition avg_seq_sigma2="<<avg_seq_var<<" Var_seq_mu="<<seq_var<<" sum="<<avg_seq_var+seq_var<<" row_Var(m)="<<z.m.var()<<"\n";
 }
}
