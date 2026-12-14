"""Exact arithmetic for a single numeric expression in a GSM8K response."""
import ast, json, re, operator
from fractions import Fraction
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}

def evaluate(expression):
    if not isinstance(expression,str) or not 0<len(expression)<=256:
        return None
    s=expression.strip()
    if not re.fullmatch(r'[0-9. +*/()\-]+',s):
        return None
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            return Fraction(ast.get_source_segment(s,node))
        if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.USub,ast.UAdd):
            return (-1 if isinstance(node.op,ast.USub) else 1)*visit(node.operand)
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left),visit(node.right))
        raise ValueError('unsupported syntax')
    try:
        t=ast.parse(s,mode='eval')
        if sum(1 for _ in ast.walk(t))>128:return None
        result=visit(t.body)
        return int(result) if result.denominator==1 else None
    except (ValueError,SyntaxError,ArithmeticError,RecursionError):
        return None

def check(raw):
    try:
        obj=json.loads(raw)
        result=evaluate(obj['equation'])
        if result is None:return raw,'skip'
        old=Fraction(str(obj['answer']).replace(',',''))
        if old==result:return raw,'agree'
        obj['answer']=result
        return json.dumps(obj,ensure_ascii=False),'changed'
    except (KeyError,TypeError,ValueError,ArithmeticError):
        return raw,'skip'
