"""Render a standard binary Gaussian PLY independently of WebGL at a recorded camera."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_gaussians(path):
    with path.open('rb') as stream:
        fields = []
        count = None
        in_vertices = False
        if stream.readline().strip() != b'ply' or stream.readline().strip() != b'format binary_little_endian 1.0':
            raise ValueError('Expected a binary little-endian 3DGS PLY')
        while line := stream.readline():
            tokens = line.decode('ascii').split()
            if tokens[:1] == ['element']:
                in_vertices = tokens[1] == 'vertex'
                if in_vertices:
                    count = int(tokens[2])
            elif in_vertices and tokens[:1] == ['property']:
                types = {'float': '<f4', 'float32': '<f4', 'uchar': 'u1', 'uint8': 'u1'}
                fields.append((tokens[2], types[tokens[1]]))
            elif tokens == ['end_header']:
                break
        if not count:
            raise ValueError('Missing Gaussian vertices')
        vertices = np.fromfile(stream, dtype=fields, count=count)
        if len(vertices) != count:
            raise ValueError('Truncated Gaussian data')
        return vertices


def columns(vertices, names):
    return np.stack([vertices[name] for name in names], axis=1)


def rotations(vertices):
    quaternion = columns(vertices, [f'rot_{i}' for i in range(4)])
    w, x, y, z = (quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True)).T
    return np.stack([
        1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)
    ], axis=-1).reshape(-1, 3, 3)


def colors(vertices, directions, degree):
    dc = columns(vertices, [f'f_dc_{i}' for i in range(3)])
    color = 0.5 + 0.2820947918 * dc
    rest_count = sum(key.startswith('f_rest_') for key in vertices.dtype.names)
    if not rest_count or degree == 0:
        return np.clip(color, 0, 1)
    coefficients = columns(vertices, [f'f_rest_{i}' for i in range(rest_count)]).reshape(len(dc), 3, -1)
    x, y, z = (directions / np.linalg.norm(directions, axis=1, keepdims=True)).T
    basis = [-.4886025119*y, .4886025119*z, -.4886025119*x]
    if degree >= 2 and coefficients.shape[-1] >= 8:
        basis.extend([1.0925484306*x*y, -1.0925484306*y*z, .3153915653*(2*z*z-x*x-y*y),
                      -1.0925484306*x*z, .5462742153*(x*x-y*y)])
    color += np.einsum('nck,nk->nc', coefficients[:, :, :len(basis)], np.stack(basis, axis=1))
    return np.clip(color, 0, 1)


def render(vertices, camera, degree):
    width, height = camera['width'], camera['height']
    fx, fy, cx, cy = (camera[key] for key in ('fx', 'fy', 'cx', 'cy'))
    pose = np.array(camera['c2w'], dtype=np.float64)
    rotation = np.diag([1, -1, -1]) @ pose[:3, :3].T
    displacement = columns(vertices, ['x', 'y', 'z']) - pose[:3, 3]
    xyz = displacement @ rotation.T
    valid = xyz[:, 2] > 1e-6
    xyz, vertices, displacement = xyz[valid], vertices[valid], displacement[valid]
    xn, yn = xyz[:, 0] / xyz[:, 2], xyz[:, 1] / xyz[:, 2]
    u, v = fx*xn+cx, fy*yn+cy
    jacobian = np.zeros((len(xyz), 2, 3))
    jacobian[:, 0, 0] = fx
    jacobian[:, 1, 1] = fy
    jacobian[:, 0, 2] = -fx * np.clip(xn, -.65*width/fx, .65*width/fx)
    jacobian[:, 1, 2] = -fy * np.clip(yn, -.65*height/fy, .65*height/fy)
    jacobian /= xyz[:, 2, None, None]

    axes = rotations(vertices) * np.exp(columns(vertices, [f'scale_{i}' for i in range(3)]))[:, None, :]
    transform = (jacobian @ rotation) @ axes
    covariance = transform @ transform.transpose(0, 2, 1) + .3 * np.eye(2)
    conics = np.linalg.inv(covariance)
    rgb = colors(vertices, displacement, degree)
    opacity = 1 / (1 + np.exp(-np.clip(vertices['opacity'], -80, 80)))
    image = np.zeros((height, width, 3), dtype=np.float32)
    radii = np.sqrt(9 * covariance.diagonal(axis1=1, axis2=2))
    visible = (u+radii[:, 0] >= 0) & (v+radii[:, 1] >= 0) & (u-radii[:, 0] < width) & (v-radii[:, 1] < height)
    indices = np.flatnonzero(visible)
    # Back-to-front alpha compositing on black. Evaluate each ellipse inside its 3-sigma footprint.
    for i in indices[np.argsort(xyz[indices, 2])[::-1]]:
        rx, ry = radii[i]
        left, right = max(0, int(np.floor(u[i]-rx))), min(width, int(np.ceil(u[i]+rx))+1)
        top, bottom = max(0, int(np.floor(v[i]-ry))), min(height, int(np.ceil(v[i]+ry))+1)
        y, x = np.ogrid[top:bottom, left:right]
        y, x = y + .5 - v[i], x + .5 - u[i]
        q = conics[i, 0, 0]*x*x + 2*conics[i, 0, 1]*x*y + conics[i, 1, 1]*y*y
        alpha = np.minimum(.99, opacity[i] * np.exp(-.5*q))
        alpha[(q > 9) | (alpha < 1/255)] = 0
        patch = image[top:bottom, left:right]
        patch += alpha[..., None] * (rgb[i] - patch)
    return np.rint(image.clip(0, 1) * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('camera', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--degree', choices=[0, 1, 2], default=0, type=int,
                        help='Active spherical harmonics degree used in the web viewer')
    args = parser.parse_args()
    image = render(read_gaussians(args.model), json.loads(args.camera.read_text()), args.degree)
    if not cv2.imwrite(str(args.output), image[:, :, ::-1]):
        raise OSError(f'Cannot write {args.output}')


if __name__ == '__main__':
    main()
