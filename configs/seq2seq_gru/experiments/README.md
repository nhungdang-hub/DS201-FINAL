# Experiment matrix

Copy `../attention.yaml` and change only the listed fields:

| Run | embedding_dim | hidden_size | num_layers | learning_rate |
|---|---:|---:|---:|---:|
| A1 | 256 | 256 | 2 | 0.001 |
| A2 | 256 | 512 | 2 | 0.001 |
| A3 | 256 | 256 | 1 | 0.001 |
| A4 | 256 | 256 | 2 | 0.0005 |
| A5 | 512 | 256 | 2 | 0.001 |

Do not launch all runs automatically. Select with validation ROUGE-L only.
