import numpy as np
import warnings
import math
from typing import Optional
import symengine as se
from numpy import inf, seterr
np.seterr(all='ignore')
warnings.filterwarnings("ignore", category=RuntimeWarning)


def process_expression_with_C(expr, c):
    expr_no_low = str(expr)
    for idx, val in enumerate(c):
        expr = expr.replace(f"Coeff{idx + 1}", str(val))
    return expr, expr_no_low


def optimize_coeffs(f, coeff_names, x, t, c: Optional):
    try:
        if not coeff_names:
            cal = f(x, [])
        else:
            cal = f(x, c)

        ans = float(np.mean((cal - t) ** 2))

        if not np.isfinite(ans):
            return 1e999
    except Exception:
        return 1e999
    return ans


def prune_coeffs(expr):
    for i in range(5):
        eq_l = expr
        c_poly = ['Coeff**' + str(i) + ".5" for i in range(1, 4)]
        c_poly += ['Coeff**' + str(i) + ".25" for i in range(1, 4)]
        c_poly += ['Coeff**' + str(i) for i in range(1, 4)]
        c_poly += [' ' + str(i) + "*Coeff" for i in range(1, 4)]
        for c in c_poly:
            if c in expr:
                expr = expr.replace(c, 'Coeff')
        for _ in range(5):
            for _ in range(5):
                expr = expr.replace('asin(Coeff)', 'Coeff')
                expr = expr.replace('acos(Coeff)', 'Coeff')
                expr = expr.replace('sin(Coeff)', 'Coeff')
                expr = expr.replace('cos(Coeff)', 'Coeff')
                expr = expr.replace('sqrt(Coeff)', 'Coeff')
                expr = expr.replace('log(Coeff)', 'Coeff')
                expr = expr.replace('exp(Coeff)', 'Coeff')
                expr = expr.replace('Coeff*Coeff', 'Coeff')
            try:
                expr = str(se.sympify(expr))
            except:
                return None
        if expr == eq_l:
            break
    return expr


def cot(x):
    return np.cos(x) / np.sin(x)


def coth(x):
    return 1.0 / np.tanh(x)


def expr_dict(x):
    local_dict = {
        'x_1': x,
        'sqrt': np.sqrt,
        'exp': np.exp,
        'log': np.log,
        'sin': np.sin,
        'cos': np.cos,
        'tan': np.tan,
        'sinh': np.sinh,
        'cosh': np.cosh,
        'tanh': np.tanh,
        'abs': np.abs,
        'Abs': np.abs,
        'arcsin': np.arcsin,
        'arccos': np.arccos,
        'arctan': np.arctan,
        'asin': np.arcsin,
        'acos': np.arccos,
        'atan': np.arctan,
        'pi': np.pi,
        'e': np.e,
        'PI': np.pi,
        'E': np.e,
        'pow': np.power,
        'zoo': float('inf'),
        'inf': float('inf'),
        'I': complex(0, 1),
        'nan': float('nan'),
        'cot': cot,
    }

    return local_dict
