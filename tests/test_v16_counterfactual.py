from copy import deepcopy
from unittest import TestCase
from tools.v16_counterfactual import intervention

class PairedMovies(TestCase):
    def setUp(self):
        self.a=dict(policy='original',recipe={'solver':{}},calibration={'source':'A'},
                    environment=dict(table_mm=1.,model={'mass':1.},layout=[[0.,0.,1.,10.],[3.,4.,1.,5.]]))
        self.b=deepcopy(self.a)
        self.b['environment']['layout'][0][:2]=[1.,-3.]
        self.names=['upstream','target']

    def test_report_signed_change(self):
        self.assertEqual(intervention(self.a,self.b,self.names),dict(object='upstream',dx_mm=1.,dy_mm=-3.))

    def test_invalid_pairs(self):
        for change in ('yaw','height','mass','second','calibration','solver'):
            b=deepcopy(self.b)
            e=b['environment']
            if change=='yaw':e['layout'][0][3]+=1.
            if change=='height':e['table_mm']+=1.
            if change=='mass':e['model']['mass']=4.
            if change=='second':e['layout'][1][0]=55.
            if change=='calibration':b['calibration']['source']='B'
            if change=='solver':b['recipe']['solver']['iteration_factor']=2
            with self.subTest(change=change):
                with self.assertRaises(ValueError):intervention(self.a,b,self.names)

    def test_no_change_is_not_a_counterfactual(self):
        with self.assertRaises(ValueError):intervention(self.a,self.a,self.names)

    def test_only_the_registered_rigid_default_can_be_omitted(self):
        self.b['recipe']['build']={'pad_scale':0.}
        self.assertEqual(intervention(self.a,self.b,self.names)['object'],'upstream')
        self.b['recipe']['build']={'pad_scale':1.}
        with self.assertRaises(ValueError):intervention(self.a,self.b,self.names)
