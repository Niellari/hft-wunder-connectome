"""Exact-equality caching of stateless instrument encoders in streaming ONNX."""

import copy
import json
import os
from pathlib import Path
import shutil

import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper


ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.with_name('deeplob-v2-memory-20261102')


def rename_state_value(value):
    for prefix in ('state_', 'next_state_'):
        if value in (prefix+'7', prefix+'8'):
            return prefix + str(int(value[len(prefix):]) + 5)
    return value


def build(name, cached, forced_reuse=()):
    model = onnx.load(PREVIOUS/'baseline/model.onnx')
    graph = model.graph
    arrays = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    original_metadata = json.loads((PREVIOUS/'baseline/deployment.json').read_text())
    # Keep the nine recurrent states semantically unchanged; insert extra float
    # states before LSTM h/c to preserve the runtime's last-two-state convention.
    for collection in (graph.input, graph.output, graph.value_info):
        for value in collection:
            value.name = rename_state_value(value.name)
    for node in graph.node:
        for field in (node.input, node.output):
            for i, value in enumerate(field):
                field[i] = rename_state_value(value)

    original_nodes = list(graph.node)
    first = next(i for i,n in enumerate(original_nodes)
                 if n.name == '/network/encoders.0/Constant')
    end = next(i for i,n in enumerate(original_nodes)
               if n.name == '/network/encoders.0/temporal.0/Concat')
    nodes = []

    def const(label, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), label))
        return label

    split_sizes = const('cache_split_sizes', np.array([52,52], np.int64))
    unsqueeze_axis = const('cache_unsqueeze_axis', np.array([1], np.int64))
    half = const('cache_half', np.array(0.5,np.float32))
    one = const('cache_one', np.ones((1,1,1,1),np.float32))
    nodes.append(h.make_node('Split',['/network/Split_output_0',split_sizes],
                             ['cache_raw_0','cache_raw_1'],axis=2,name='cache_split'))
    extras = [(7,[1,1,1,52]),(8,[1,32,1,1]),(9,[1,1,1,52]),
              (10,[1,32,1,1]),(11,[1,1,1,1])]
    for index, shape in extras:
        graph.input.append(h.make_tensor_value_info(f'state_{index}',TensorProto.FLOAT,shape))
        graph.output.append(h.make_tensor_value_info(f'next_state_{index}',TensorProto.FLOAT,shape))

    for instrument in range(2):
        prefix = f'spatial_cache_{instrument}'
        raw = f'cache_raw_{instrument}'
        current = prefix+'_current'
        nodes.append(h.make_node('Unsqueeze',[raw,unsqueeze_axis],[current]))
        previous = f'state_{7+2*instrument}'
        previous_spatial = f'state_{8+2*instrument}'
        body = []
        weight = f'onnx::MatMul_{257+instrument}'
        bias = f'network.encoders.0.projection.{instrument}.bias'
        body.append(h.make_node('MatMul',[raw,weight],[prefix+'_projection']))
        body.append(h.make_node('Add',[prefix+'_projection',bias],[prefix+'_projected']))
        body.append(h.make_node('Unsqueeze',[prefix+'_projected',unsqueeze_axis],[prefix+'_x']))
        value=prefix+'_x'
        for stage in range(3):
            original_prefix=f'network.encoders.0.spatial.{stage}'
            original_weight=arrays[original_prefix+'.weight']
            original_bias=arrays[original_prefix+'.bias']
            out_group=len(original_bias)//2
            sl=slice(instrument*out_group,(instrument+1)*out_group)
            w=const(prefix+f'_weight_{stage}',original_weight[sl].copy())
            b=const(prefix+f'_bias_{stage}',original_bias[sl].copy())
            source=next(n for n in original_nodes
                        if n.name==f'/network/encoders.0/spatial.{stage}/Conv')
            attributes={a.name:h.get_attribute_value(a) for a in source.attribute}
            attributes['group']=1
            convolved=prefix+f'_conv_{stage}'
            activated=prefix+f'_act_{stage}'
            body.append(h.make_node('Conv',[value,w,b],[convolved],**attributes))
            body.append(h.make_node('LeakyRelu',[convolved],[activated],alpha=0.01))
            value=activated
        output=prefix+'_output'
        if instrument in forced_reuse:
            nodes.append(h.make_node('Identity',[previous_spatial],[output]))
        elif instrument in cached:
            # All comparisons occur in the ONNX graph: one runtime call per
            # event, not a separate Python/session call for each instrument.
            nodes.extend([
                h.make_node('Equal',[current,previous],[prefix+'_equal']),
                h.make_node('Greater',['state_11',half],[prefix+'_valid']),
                h.make_node('And',[prefix+'_equal',prefix+'_valid'],[prefix+'_all']),
                h.make_node('Cast',[prefix+'_all'],[prefix+'_integer'],to=TensorProto.INT64),
                h.make_node('ReduceMin',[prefix+'_integer'],[prefix+'_minimum'],keepdims=0),
                h.make_node('Cast',[prefix+'_minimum'],[prefix+'_hit'],to=TensorProto.BOOL),
            ])
            then_output=prefix+'_then'
            then_graph=h.make_graph(
                [h.make_node('Identity',[previous_spatial],[then_output])],
                prefix+'_reuse',[],
                [h.make_tensor_value_info(then_output,TensorProto.FLOAT,[1,32,1,1])],
            )
            else_graph=h.make_graph(body,prefix+'_compute',[],
                [h.make_tensor_value_info(value,TensorProto.FLOAT,[1,32,1,1])])
            nodes.append(h.make_node('If',[prefix+'_hit'],[output],name=prefix+'_if',
                                     then_branch=then_graph,else_branch=else_graph))
        else:
            nodes.extend(body)
            nodes.append(h.make_node('Identity',[value],[output]))
        nodes.append(h.make_node('Identity',[current],[f'next_state_{7+2*instrument}']))
        nodes.append(h.make_node('Identity',[output],[f'next_state_{8+2*instrument}']))
    nodes.append(h.make_node('Identity',[one],['next_state_11']))
    nodes.append(h.make_node('Concat',['spatial_cache_0_output','spatial_cache_1_output'],
        ['/network/encoders.0/activation_2/LeakyRelu_output_0'],axis=1))
    del graph.node[:]
    graph.node.extend(original_nodes[:first]+nodes+original_nodes[end:])
    # Original grouped spatial weights are dead; remove them to avoid counting
    # unused duplicate weights in this throwaway model.
    dead={f'network.encoders.0.spatial.{stage}.{part}'
          for stage in range(3) for part in ('weight','bias')}
    if not cached:
        dead.add('cache_half')
    for instrument in forced_reuse:
        dead.add(f'onnx::MatMul_{257+instrument}')
        dead.add(f'network.encoders.0.projection.{instrument}.bias')
        dead.update(f'spatial_cache_{instrument}_{part}_{stage}'
                    for part in ('weight','bias') for stage in range(3))
    del_initializers=[copy.deepcopy(v) for v in graph.initializer if v.name not in dead]
    del graph.initializer[:]
    graph.initializer.extend(del_initializers)
    onnx.checker.check_model(model,full_check=True)
    folder=ROOT/name
    folder.mkdir(exist_ok=True)
    onnx.save(model,folder/'model.onnx')
    metadata=copy.deepcopy(original_metadata)
    shapes=[v['shape'] for v in original_metadata['states'][:7]]
    shapes.extend(shape for _,shape in extras)
    shapes.extend(v['shape'] for v in original_metadata['states'][7:])
    metadata['states']=[dict(input=f'state_{i}',output=f'next_state_{i}',shape=shape,dtype='float32')
                        for i,shape in enumerate(shapes)]
    (folder/'deployment.json').write_text(json.dumps(metadata))
    shutil.copyfile(PREVIOUS/'baseline/solution.py',folder/'solution.py')
    print('Prepared',name,'with',len(shapes),'states',flush=True)


def main():
    baseline=ROOT/'baseline'
    baseline.mkdir(exist_ok=True)
    for name in ('model.onnx','solution.py','deployment.json'):
        shutil.copyfile(PREVIOUS/'baseline'/name,baseline/name)
    if not (ROOT/'features.npy').exists():
        os.link(PREVIOUS/'features.npy',ROOT/'features.npy')
    shutil.copyfile(PREVIOUS/'benchmark.py',ROOT/'benchmark.py')
    manifest=json.loads((PREVIOUS/'manifest.json').read_text())
    manifest['purpose']='Stateless spatial cache spike; fixed original v2 weights, no training'
    manifest['variants']=['baseline','split_control','spatial_cache','cache_i1']
    x=np.load(ROOT/'features.npy')
    manifest['unchanged_transitions']={}
    for name,a,b in [('i0',0,52),('i1',52,104),('aux',104,112),('both_instruments',0,104)]:
        same=np.all(x[:,1:,a:b]==x[:,:-1,a:b],axis=-1)
        manifest['unchanged_transitions'][name]=dict(count=int(same.sum()),
                                                   total=int(same.size),fraction=float(same.mean()))
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    build('split_control',set())
    build('spatial_cache',{0,1})
    build('cache_i1',{1})
    print(json.dumps(manifest['unchanged_transitions'],indent=2))


if __name__=='__main__':
    main()
