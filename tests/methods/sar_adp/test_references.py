import unittest
import torch

from advpur.common.config import load_config
from advpur.methods.sar_adp.references import map_domain,build_teacher


class ReferenceTests(unittest.TestCase):
    def test_linear_display_already_represents_relative_amplitude(self):
        x = torch.tensor([0., .25, .5, .75, 1.]).reshape(1, 1, 1, 5)
        manifest = {"gray_representation": "linear_amplitude"}
        for domain, expected in (("display", x), ("amplitude", x), ("intensity", x.square())):
            value = map_domain(x, {"input_space": domain}, manifest)
            torch.testing.assert_close(value, expected)
            torch.testing.assert_close(map_domain(value, {"input_space": domain}, manifest, inverse=True), x)

    def test_v3_sqrt_display_uses_relative_amplitude_and_intensity(self):
        x=torch.tensor([0.,.25,.5,.75,1.]).reshape(1,1,1,5)
        manifest={'gray_representation':'sqrt_amplitude','display_clip_amplitude':[0.,.3312064740061753]}
        for domain,power in [('amplitude',2),('intensity',4)]:
            value=map_domain(x,{'input_space':domain},manifest)
            torch.testing.assert_close(value,x.pow(power))
            torch.testing.assert_close(map_domain(value,{'input_space':domain},manifest,inverse=True),x)

    def test_unknown_physical_mapping_is_not_guessed(self):
        with self.assertRaisesRegex(ValueError,'Unknown display mapping'):
            map_domain(torch.ones(1,1,2,2),{'input_space':'amplitude'},{})

    def test_physical_domain_round_trip(self):
        x=torch.linspace(.1,.9,20).reshape(1,1,4,5)
        manifest={'display_clip_db':[-52.,-9.]}
        for domain in ['amplitude','intensity']:
            actual=map_domain(map_domain(x,{'input_space':domain},manifest),{'input_space':domain},manifest,inverse=True)
            torch.testing.assert_close(actual,x,atol=1e-6,rtol=1e-6)

    def test_lee_is_not_silently_accepted_as_paper_teacher(self):
        config=load_config('configs/experiments/sar_adp/benchmark.yaml',['sar_adp.teacher.type=lee'])
        with self.assertRaises(ValueError):build_teacher(config,'cpu')

    def test_sar_cam_forward_and_training_gradient(self):
        config=load_config('configs/experiments/sar_adp/smoke.yaml',['sar_adp.teacher.type=sar_cam'])
        teacher,_=build_teacher(config,'cpu',trainable=True)
        x=torch.rand(1,1,32,32)
        output=teacher(x)
        self.assertEqual(output.shape,x.shape)
        (output-x).square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in teacher.parameters()))
