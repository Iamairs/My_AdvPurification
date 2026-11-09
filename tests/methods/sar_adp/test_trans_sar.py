import unittest
import torch
from advpur.common.config import ROOT
from advpur.methods.sar_adp.trans_sar import TransSARTeacher


class TransSARTests(unittest.TestCase):
    def test_released_weights_and_exact_test_preprocessing(self):
        path=ROOT/'third_party/sar_adp/trans_sar/pretrained_models/model.pth'
        self.assertTrue(path.is_file())
        model=TransSARTeacher(path,'cpu')
        x=torch.linspace(0,1,128*128).reshape(1,1,128,128)
        with torch.no_grad():
            actual=model(x)
            expected=(model.model((x*255+1)/256)*256-1)/255
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        self.assertEqual(actual.shape,x.shape)
        self.assertTrue(torch.isfinite(actual).all())
