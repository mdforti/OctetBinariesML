"""Symbolic predictions and fixed weights from held-out validation MSE."""
import sys
import numpy as np
from trial_common import CORE
sys.path.insert(0,str(CORE))
from final_krr_weighting import ERROR_FLOOR_EV2,combine
from feature_domains import validate_values

def evaluate_basis(expressions,raw):
    raw=np.asarray(raw,dtype=float)
    unary={'inv':lambda x:1/x,'abs':np.abs,'exp':np.exp,'neg_exp':lambda x:np.exp(-x),'nexp':lambda x:np.exp(-x),
        'log':np.log,'sq':np.square,'cb':lambda x:x**3,'sqrt':np.sqrt,'cbrt':np.cbrt}
    binary={'add':np.add,'sub':np.subtract,'abs_diff':lambda a,b:np.abs(a-b),'abd':lambda a,b:np.abs(a-b),'mult':np.multiply,'div':np.divide}
    columns=[]
    with np.errstate(over='raise',divide='raise',invalid='raise',under='ignore'):
        for expression in expressions:
            stack=[]
            for token in expression.split('|'):
                if token.isdigit():stack.append(raw[:,int(token)])
                elif token in unary:stack.append(unary[token](stack.pop()))
                elif token in binary:
                    right=stack.pop();left=stack.pop();stack.append(binary[token](left,right))
                else:raise ValueError('Unsupported SISSO expression token: '+token)
            if len(stack)!=1:raise ValueError('Invalid SISSO postfix expression')
            columns.append(stack[0])
    basis=np.column_stack(columns)
    if not np.isfinite(basis).all():raise ArithmeticError('Nonfinite descriptor value')
    return basis

def prediction(definition,raw):
    raw=validate_values(definition['primary_domains'],raw)
    basis=evaluate_basis(definition['postfix'],raw)
    coefficients=np.asarray(definition['coefficients'],dtype=float)
    pred=basis@coefficients[:-1]+coefficients[-1]
    if not np.isfinite(pred).all():raise ArithmeticError('Nonfinite symbolic prediction')
    return pred

def validation_record(truth,pred):
    truth=np.asarray(truth,dtype=float);pred=np.asarray(pred,dtype=float)
    if truth.ndim!=1 or truth.shape!=pred.shape or len(truth)<2:
        raise ValueError('Aligned held-out validation vectors required')
    if not np.isfinite(truth).all() or not np.isfinite(pred).all():
        raise ValueError('Finite held-out validation values required')
    squared=(pred-truth)**2;mse=float(np.mean(squared))
    if not np.isfinite(mse) or mse<0:raise ArithmeticError('Invalid validation MSE')
    return dict(validation_mse=mse,validation_risk_eV2=mse+ERROR_FLOOR_EV2,
                validation_predictions=pred.tolist(),validation_squared_errors=squared.tolist())

def combine_fixed(predictions,validation_mse):
    predictions=np.asarray(predictions,dtype=float);mse=np.asarray(validation_mse,dtype=float)
    if predictions.ndim!=2 or predictions.shape[1]!=20 or mse.shape!=(20,):
        raise ValueError('Exactly20 members and their20 validation MSE values required')
    if not np.isfinite(mse).all() or not (mse>=0).all():raise ValueError('Finite nonnegative validation MSE required')
    risks=np.broadcast_to(mse+ERROR_FLOOR_EV2,predictions.shape)
    mean,weights=combine(predictions,risks)
    if not np.array_equal(weights,np.broadcast_to(weights[0],weights.shape)):
        raise ArithmeticError('Validation-only weights must be constant across queries')
    return mean,weights,risks

