from runner import *

def finish():
    results=json.loads((RUN/'results.json').read_text())
    variant='weighted_mse'
    valid=SequenceDataset(ROOT/'data/valid.parquet',mask_path=ROOT/'data/valid_mask.parquet')
    screen=valid.sample(cfg['selection_batches'],cfg['selection_seed'])
    status(phase='full_validation',variant=variant,done=0,total=1873,restarted_after_interruption=True)
    model=load_model(RUN/variant/'artifact');model.feature_compile='off';model.network.to('cuda');model.network.eval()
    proxy=Tracked(model,set(screen.sequence_ids),variant)
    report=evaluate(proxy,valid,split='valid',artifact=str(RUN/variant/'validated-artifact'))
    assert abs(score(np.array([r['moments'] for r in proxy.records]).sum(0))-report['weighted_pearson'])<1e-10
    results['variants'][variant].update(full=report,heldout=proxy.held.result())
    write(variant+'/validation_moments.json',proxy.records)
    save_model(model,RUN/variant/'validated-artifact',full_validation_report=report)
    selection=set(screen.sequence_ids)
    records={}
    for name in ['mse',variant]:
        records[name]={r['seq_ix']:np.array(r['moments']) for r in json.loads((RUN/name/'validation_moments.json').read_text()) if r['seq_ix'] not in selection}
    ids=list(records['mse']);assert set(ids)==set(records[variant])
    control=np.array([records['mse'][i] for i in ids]);alt=np.array([records[variant][i] for i in ids])
    rng=np.random.default_rng(cfg['bootstrap_seed']);deltas=[]
    for _ in range(cfg['bootstrap_repetitions']):
        ix=rng.integers(0,len(ids),len(ids))
        deltas.append(score(alt[ix].sum(0))-score(control[ix].sum(0)))
    results['selected_alternative']=variant
    results['paired_heldout_bootstrap']=dict(repetitions=len(deltas),resampling_unit='complete sequence',delta=score(alt.sum(0))-score(control.sum(0)),ci95=np.quantile(deltas,[.025,.975]).tolist())
    write('results.json',results)
    lines=['# DeepLOB v5: сравнение функций потерь','', 'Одинаковое короткое дообучение от checkpoint после одной полной эпохи: 1024 из 10607 train-последовательностей (не полная вторая эпоха), по 2528 шагов AdamW. Стартовые веса, оптимизатор, RNG, данные, chunk=256, группа=32, LR=0.0003 одинаковые.','', '| Loss | WP: отбор (256) | WP: вся validation (1873) | WP: остаток (1617) | Дообучение, с | Ограничение градиента, шагов |','|---|---:|---:|---:|---:|---:|']
    for name,r in results['variants'].items():
        full=r.get('full',{}).get('weighted_pearson');held=r.get('heldout',{}).get('weighted_pearson')
        full=f'{full:.8f}' if full is not None else '—';held=f'{held:.8f}' if held is not None else '—'
        lines.append(f"| {name} | {r['selection']['weighted_pearson']:.8f} | {full} | {held} | {r['train_seconds']:.1f} | {r['training_statistics']['clipped_updates']}/2528 |")
    lines+=['',f"Парный bootstrap разницы WP weighted MSE − MSE на остатке validation: {results['paired_heldout_bootstrap']}.",'','Исходная v5: WP на полной validation 0.6385706222200029. Основное сравнение — с одинаково дообученным MSE. Остаток из 1617 последовательностей не участвовал в отборе функции потерь; он относится к тому же validation split, это не скрытый тест. Bootstrap по последовательностям даёт приблизительную оценку разброса, а не гарантию тестового результата.','', 'Формулы: weighted MSE — веса abs(clip(y,-2,2)), нормировка отдельно по каждому таргету, остаток p-y без clipping; смеси — обычный MSE + 0.1/0.5*(1-rho), rho взвешенная корреляция внутри обучающего чанка с clipping y,p. Официальный WP считается глобально, без усреднения корреляций последовательностей.','', 'Все варианты используют frozen source_snapshot, CUDA FP32, TF32 off, feature_compile off. Исходные веса и общий код проекта не менялись этим экспериментом. Для weighted MSE значительно чаще срабатывал gradient clipping; отдельного подбора LR и clipping не проводилось.','', 'Две корреляционные смеси прошли только отбор. Полная validation выполнена для MSE и weighted MSE. Инференс-артефакты: <variant>/validated-artifact/{metadata.yaml,weights.pt}; не являются checkpoint с состоянием оптимизатора.','', 'Первый процесс был прерван после 900 последовательностей последнего прохода. Weighted MSE проверен повторно с начала из сохранённых весов; прерванный проход не включён в итог.']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    status(phase='complete',alternative=variant,bootstrap=results['paired_heldout_bootstrap'])
if __name__=='__main__':
    try:finish()
    except BaseException as exc:
        status(phase='failed',error=repr(exc));traceback.print_exc();raise
