"""核对演练输入的交换格式、张量关系和访问方式。"""
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:  # 兼容 python -I（隔离模式不自动加入脚本目录）
    sys.path.insert(0, str(_ROOT))
from inspect_materials import read_materials


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.data, self.arrays = read_materials()

    def test_arrays_are_read_only_mapped(self):
        self.assertTrue(self.arrays)
        self.assertTrue(all(isinstance(array, np.memmap) and not array.flags.writeable
                            for array in self.arrays.values()))

    def test_related_observations_are_present(self):
        mask = self.arrays['mask']
        self.assertEqual(self.arrays['x'].dtype,np.dtype('float16'))
        self.assertTrue(np.isnan(self.arrays['x'][mask==0]).all())
        self.assertFalse(mask[:,:,3].any())
        self.assertFalse(np.array_equal(mask[2],self.arrays['mask_revised']))
        self.assertEqual(self.data['events'][7]['version'],'initial')
        self.assertGreater(self.arrays['long_dy'].nbytes,self.data['long_profile']['workspace'])

