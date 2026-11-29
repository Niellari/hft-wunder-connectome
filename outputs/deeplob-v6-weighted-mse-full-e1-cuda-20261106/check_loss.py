from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'source_snapshot'))
import numpy as np
import torch
from hft.data.datasets import SequenceBatch
from hft.models.training import TrainingConfig,fit_recurrent_batch

class Constant(torch.nn.Module):
    def __init__(self):
        super().__init__();self.value=torch.nn.Parameter(torch.zeros(2))
    def initial_state(self,batch_size):return None
    def detach_state(self,state):return None
    def forward(self,x,state):return self.value.expand(x.shape[0],x.shape[1],2),state

torch.set_num_threads(4)
for device in ['cpu','cuda']:
    for loss,expected in [('weighted_mse',.3),('mse',.25)]:
        batches=[]
        for seq,value in enumerate([1.,4.]):
            y=np.full((20000,2),value,dtype=np.float32);y[:99]=1e6
            batches.append(SequenceBatch(seq,np.arange(20000),np.zeros((20000,1),np.float32),y,np.arange(20000)>=99,None))
        net=Constant().to(device)
        stats=fit_recurrent_batch(net,tuple(batches),optimizer=torch.optim.SGD(net.parameters(),lr=.1),training=TrainingConfig(chunk_length=20000,batch_size=2,gradient_clip=1e12,device=device,loss={'name':loss})).statistics
        torch.testing.assert_close(net.value,torch.full((2,),expected,device=device),atol=2e-6,rtol=2e-6)
        assert abs(stats.loss_total/stats.elements-8.5)<1e-6
        assert stats.updates==1
print('PASS: weighted/MSE gradients, warm-up exclusion, true MSE reporting, CPU/CUDA')
