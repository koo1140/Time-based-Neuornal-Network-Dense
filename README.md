# Time-based-Neuornal-Network-Dense

## AI now lives in time.
* I uploaded my code for stateful Neuronal Network
> This network is a fully connected “temporal” architecture where each neuron sees not only the neurons in earlier layers of the current computation, but also all neurons from the previous computation step (tick). By spreading information across layers and time, no single neuron can memorize an input-output pair directly. Instead, the network learns patterns in a distributed way, naturally favoring generalization over memorization. This makes it useful for tasks where datasets are small or where overfitting is a risk, because the architecture itself prevents simple lookup-table memorization and encourages learning the underlying rules.

## Outputs prove it
```
Epoch 200, Loss: 0.000091
Epoch 400, Loss: 0.000034
Epoch 600, Loss: 0.000018
Epoch 800, Loss: 0.000012
Epoch 1000, Loss: 0.000008
Epoch 1200, Loss: 0.000006
Epoch 1400, Loss: 0.000005
Epoch 1600, Loss: 0.000004
Epoch 1800, Loss: 0.000003
Epoch 2000, Loss: 0.000002
Final predictions (raw):
 [[7.0460670e-04]
 [9.9793684e-01]
 [9.9922490e-01]
 [2.1156450e-03]]
Rounded predictions:
 [[0.]
 [1.]
 [1.]
 [0.]]
```
