from arithmetic import evaluate,check
import unittest
class TestArithmetic(unittest.TestCase):
    def test_decimal(self):
        self.assertEqual(evaluate('(0.1+0.2)*10'),3)
    def test_negative(self):
        self.assertEqual(evaluate('-(2+3)*4/2'),-10)
    def test_skip(self):
        for x in ('2/3','2/0','7=7','2**2','4//2','1+2; 3','abs(-3)','a','2'*257,'',None):
            self.assertIsNone(evaluate(x))
    def test_invalid_json(self):
        for x in ['{}','3','extra {"answer":3}']:
            self.assertEqual(check(x),(x,'skip'))
    def test_change(self):
        import json
        self.assertEqual(json.loads(check('{"equation":"6*7","answer":24}')[0])['answer'],42)
    def test_same(self):
        raw='{"equation":"600+400","answer":"1,000"}'
        self.assertEqual(check(raw),(raw,'agree'))
