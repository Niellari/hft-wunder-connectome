"""Keep two static graphs in RAM and dispatch by a byte-exact i1 cache key."""

import copy
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper

import prepare as p


def main():
    root=Path(__file__).resolve().parent
    folder=root/'cache_i1_dispatch'
    folder.mkdir(exist_ok=True)
    model=onnx.load(p.PREVIOUS/'baseline/model.onnx')
    graph=model.graph
    for collection in (graph.input,graph.output,graph.value_info):
        for value in collection:
            value.name=p.rename_state_value(value.name)
    for node in graph.node:
        for field in (node.input,node.output):
            for i,value in enumerate(field):
                field[i]=p.rename_state_value(value)
    extras=[(7,[1,1,1,52]),(8,[1,32,1,1]),(9,[1,1,1,52]),
            (10,[1,32,1,1]),(11,[1,1,1,1])]
    for index,shape in extras:
        graph.input.append(h.make_tensor_value_info(f'state_{index}',TensorProto.FLOAT,shape))
        graph.output.append(h.make_tensor_value_info(f'next_state_{index}',TensorProto.FLOAT,shape))
    for name,value in [('dispatch_axis',np.array([1],np.int64)),
                       ('dispatch_split',np.array([32,32],np.int64)),
                       ('dispatch_one',np.ones((1,1,1,1),np.float32))]:
        graph.initializer.append(numpy_helper.from_array(value,name))
    graph.node.extend([
        h.make_node('Unsqueeze',['/network/encoders.0/Split_output_0','dispatch_axis'],['next_state_7']),
        h.make_node('Unsqueeze',['/network/encoders.0/Split_output_1','dispatch_axis'],['next_state_9']),
        h.make_node('Split',['/network/encoders.0/activation_2/LeakyRelu_output_0','dispatch_split'],
                    ['next_state_8','next_state_10'],axis=1),
        h.make_node('Identity',['dispatch_one'],['next_state_11']),
    ])
    onnx.checker.check_model(model,full_check=True)
    onnx.save(model,folder/'model.onnx')
    p.build('dispatch_hit',set(),forced_reuse={1})
    shutil.copyfile(root/'dispatch_hit/model.onnx',folder/'hit.onnx')
    shutil.copyfile(root/'dispatch_hit/deployment.json',folder/'deployment.json')
    source=(root/'baseline/solution.py').read_text()
    source=source.replace(
        '        inputs = {node.name: node for node in self.session.get_inputs()}',
        '        self._hit_session = ort.InferenceSession(str(root / "hit.onnx"), '
        'sess_options=options, providers=["CPUExecutionProvider"])\n'
        '        inputs = {node.name: node for node in self.session.get_inputs()}',
    )
    source=source.replace('        self.features = np.zeros(',
                          '        self._last_i1_key = None\n        self.features = np.zeros(')
    source=source.replace('for index in range(4):','for index in range(8):')
    source=source.replace('inputs = self._zero_states if index >= 2 else self._banks[source]',
                          'inputs = self._zero_states if index % 4 >= 2 else self._banks[source]')
    source=source.replace('binding = self.session.io_binding()',
                          'binding = (self._hit_session if index >= 4 else self.session).io_binding()')
    source=source.replace('        self.features[0, 0] = state',
        '        key = state[52:104].tobytes()\n'
        '        reuse = not new_sequence and key == self._last_i1_key\n'
        '        session = self._hit_session if reuse else self.session\n'
        '        self.features[0, 0] = state')
    source=source.replace('binding = self._bindings[self._source + (2 if new_sequence else 0)]',
                          'binding = self._bindings[self._source + (2 if new_sequence else 0) + (4 if reuse else 0)]')
    source=source.replace('self.session.run_with_iobinding(binding)',
                          'session.run_with_iobinding(binding)')
    source=source.replace('        self.states = self._banks[target]',
                          '        self.states = self._banks[target]\n        self._last_i1_key = key')
    (folder/'solution.py').write_text(source)
    manifest=json.loads((root/'manifest.json').read_text())
    if 'cache_i1_dispatch' not in manifest['variants']:
        manifest['variants'].append('cache_i1_dispatch')
    x=np.load(root/'features.npy')
    hits=sum(x[b,t,52:104].tobytes()==x[b,t-1,52:104].tobytes()
             for b in range(5) for t in range(1,20000))
    manifest['dispatch_byte_exact_i1_hits']=hits
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Prepared two-session i1 dispatcher; byte-exact real hits:',hits)


if __name__=='__main__':
    main()
