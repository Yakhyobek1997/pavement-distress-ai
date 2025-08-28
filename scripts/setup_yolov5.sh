#!/usr/bin/env bash
set -e
if [ ! -d "yolov5" ]; then
  git clone https://github.com/ultralytics/yolov5.git
fi
cd yolov5
pip install -r requirements.txt
cd ..

python - <<'PY'
import os
p = "yolov5/models/common.py"
src = open(p,'r',encoding='utf-8').read()
if "class SELayer(" not in src:
    src += '''
class SELayer(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(c, c//r, bias=False),
                                nn.SiLU(),
                                nn.Linear(c//r, c, bias=False),
                                nn.Sigmoid())
    def forward(self, x):
        b,c,_,_ = x.size()
        y = self.pool(x).view(b,c)
        y = self.fc(y).view(b,c,1,1)
        return x * y
'''
    open(p,'w',encoding='utf-8').write(src)
    print("SELayer appended to", p)
else:
    print("SELayer already present")
print("YOLOv5 ready.")
PY
