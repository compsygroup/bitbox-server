import pandas as pd
import numpy as np

def read_rectangles(file):
    _data = np.loadtxt(file, ndmin=2)
    data = pd.DataFrame(_data, columns=['x', 'y', 'w', 'h'])  

    dict = {
        'backend': '3di',
        'frame count': data.shape[0],
        'type': 'rectangle',
        'format': 'for each frame (rows) [x, y, w, h] values of the detected rectangles',
        'dimension': 2,
        'data': data
    }
    
    return dict


def read_pose(file):
    _data = np.loadtxt(file, ndmin=2)
    # first three are translation, ignore middle three (Euclid-Rodrigues parameterization), last three are angles in radians
    # we change the order to have pitch (Rx), yaw (Ry), roll (Rz)
    _data = _data[:, [0, 1, 2, 7, 6, 8]]
    data = pd.DataFrame(_data, columns=['tx', 'ty', 'tz', 'rx', 'ry', 'rz'])  

    dict = {
        'backend': '3di',
        'frame count': data.shape[0],
        'type': 'pose',
        'format': 'for each frame (rows) [tx, ty, tz, rx, ry, rz] values of the detected face pose',
        'dimension': 3,
        'data': data
    }

    return dict

def read_landmarks(file):
    _data = np.loadtxt(file, ndmin=2)
    num_cols = _data.shape[1]

    if num_cols == 102:  # 51 * 2
        schema = 'ibug51'
        axes = 'xy'
        dim = 2
        lm_type = 'landmark'
        fmt = 'for each frame (rows) [x, y] values of the detected landmarks'
    elif num_cols == 153:  # 51 * 3
        schema = 'ibug51'
        axes = 'xyz'
        dim = 3
        lm_type = 'landmark-can'
        fmt = 'for each frame (rows) [x, y, z] values of the canonicalized landmarks'
    else:
        raise ValueError("Unrecognized landmark schema.")

    num_landmarks = num_cols // dim
    column_list = [f'{c}{i}' for i in range(num_landmarks) for c in axes]
    data = pd.DataFrame(_data, columns=column_list)

    return {
        'backend': '3di',
        'frame count': data.shape[0],
        'type': lm_type,
        'format': fmt,
        'schema': schema,
        'dimension': dim,
        'data': data
    }

    
def read_expression(file):
    _data = np.loadtxt(file, ndmin=2)
    num_coeff = _data.shape[1]
    
    if num_coeff == 79:
        backend = '3di'
        schema = '3di-g79'
        column_list = ['ge' + str(i) for i in range(num_coeff)]
        format = 'for each frame (rows) [ge0, ge1, ..., ge78] values corresponding to global expression coefficients'
    elif num_coeff == 50:
        backend = 'facialbasis'
        schema = 'facialbasis-l50'
        le_idx = {'lb': (0,5),
                  'rb': (5,10),
                  'no': (10,13),
                  'le': (13,20),
                  're': (20,27),
                  'mo': (27,50)}
        column_list = []
        for key, value in le_idx.items():
            for i, v in enumerate(range(value[0], value[1])):
                column_list.append(f'{key}{i}')
        format = 'for each frame (rows) [lb0, lb1, ...] values corresponding to localized expression coefficients'
    else:
        raise ValueError(f"Unrecognized expression schema.")
      
    data = pd.DataFrame(_data, columns=column_list)  

    dict = {
        'backend': backend,
        'frame count': data.shape[0],
        'type': 'expression',
        'format': format,
        'schema': schema,
        'dimension': 3,
        'data': data
    }
    
    return dict
