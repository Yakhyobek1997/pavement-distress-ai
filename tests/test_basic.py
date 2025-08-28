
def test_configs_exist():
    import os
    assert os.path.exists("configs/data.yaml")
    assert os.path.exists("configs/hyp.yaml")
    assert os.path.exists("configs/yolov5s_se.yaml")
