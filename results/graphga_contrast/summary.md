# Graph-GA contrast (graphga_contrast)

baseline arm: Graph-GA   checkpoint: final

arm                    cells distinct  tanimoto  best rew  core kept
Graph-GA                 100    100.0    0.5167    0.7373       8.0%
curriculum-cosine        100     38.8    0.5222    0.5601     100.0%
curriculum-linear        100     38.2    0.5224    0.5601     100.0%
curriculum-step          100     39.2    0.5217    0.5607     100.0%
fixed@p0.25              100     39.7    0.5232    0.5600     100.0%
fixed@p0.5               100     40.8    0.5210    0.5622     100.0%
loosening-cosine         100     46.1    0.5208    0.5657     100.0%
loosening-linear         100     44.9    0.5201    0.5647     100.0%
loosening-step           100     47.8    0.5209    0.5675     100.0%

## paired per-lead, arm minus baseline

### best reward
  curriculum-cosine        -0.1772  p=0.0020  leads favouring arm 0/10
  curriculum-linear        -0.1772  p=0.0020  leads favouring arm 0/10
  curriculum-step          -0.1766  p=0.0020  leads favouring arm 0/10
  fixed@p0.25              -0.1772  p=0.0020  leads favouring arm 0/10
  fixed@p0.5               -0.1751  p=0.0020  leads favouring arm 0/10
  loosening-cosine         -0.1716  p=0.0020  leads favouring arm 0/10
  loosening-linear         -0.1726  p=0.0020  leads favouring arm 0/10
  loosening-step           -0.1698  p=0.0020  leads favouring arm 0/10

### best reward, subsampled to n=38
  curriculum-cosine        -0.1696  p=0.0020  leads favouring arm 0/10
  curriculum-linear        -0.1696  p=0.0020  leads favouring arm 0/10
  curriculum-step          -0.1690  p=0.0020  leads favouring arm 0/10
  fixed@p0.25              -0.1697  p=0.0020  leads favouring arm 0/10
  fixed@p0.5               -0.1675  p=0.0020  leads favouring arm 0/10
  loosening-cosine         -0.1640  p=0.0020  leads favouring arm 0/10
  loosening-linear         -0.1650  p=0.0020  leads favouring arm 0/10
  loosening-step           -0.1622  p=0.0020  leads favouring arm 0/10

### rank change, boltz
  Graph-GA                 -0.2536
  best-of-N                -0.3713
  curriculum-cosine        -0.3787
  curriculum-linear        -0.3798
  curriculum-step          -0.3756
  fixed@p0.25              -0.3910
  fixed@p0.5               -0.3746
  loosening-cosine         -0.3805
  loosening-linear         -0.3834
  loosening-step           -0.3800

  best-of-N                -0.1177  p=0.1934  leads favouring arm 3/10
  curriculum-cosine        -0.1251  p=0.1309  leads favouring arm 4/10
  curriculum-linear        -0.1262  p=0.1309  leads favouring arm 4/10
  curriculum-step          -0.1221  p=0.1309  leads favouring arm 4/10
  fixed@p0.25              -0.1375  p=0.1309  leads favouring arm 4/10
  fixed@p0.5               -0.1211  p=0.1934  leads favouring arm 4/10
  loosening-cosine         -0.1269  p=0.1602  leads favouring arm 4/10
  loosening-linear         -0.1298  p=0.1602  leads favouring arm 4/10
  loosening-step           -0.1264  p=0.1602  leads favouring arm 4/10

### rank change, vina
  Graph-GA                 -0.2015
  best-of-N                +0.0281
  curriculum-cosine        +0.0949
  curriculum-linear        +0.0998
  curriculum-step          +0.0935
  fixed@p0.25              +0.0842
  fixed@p0.5               +0.0845
  loosening-cosine         +0.0783
  loosening-linear         +0.0814
  loosening-step           +0.0800

  best-of-N                +0.2296  p=0.0059  leads favouring arm 9/10
  curriculum-cosine        +0.2965  p=0.0039  leads favouring arm 9/10
  curriculum-linear        +0.3013  p=0.0020  leads favouring arm 10/10
  curriculum-step          +0.2950  p=0.0039  leads favouring arm 9/10
  fixed@p0.25              +0.2857  p=0.0039  leads favouring arm 9/10
  fixed@p0.5               +0.2860  p=0.0020  leads favouring arm 10/10
  loosening-cosine         +0.2798  p=0.0020  leads favouring arm 10/10
  loosening-linear         +0.2829  p=0.0020  leads favouring arm 10/10
  loosening-step           +0.2815  p=0.0020  leads favouring arm 10/10

