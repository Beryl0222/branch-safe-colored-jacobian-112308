"""核对交换资料的字段和数值关系。"""
import json
from pathlib import Path
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "data" / "exchange.json"
        self.data = json.loads(source.read_text(encoding="utf-8"))

    def test_exchange_data(self):
        from physics import outcomes
        initial = {row[0]: row[1] for row in self.data['variables']}
        self.assertEqual(outcomes(self.data['rows'],initial)['cond0'][1], 'inactive')
        initial['q0'] += .01
        self.assertEqual(outcomes(self.data['rows'],initial)['cond0'][1], 'active')
