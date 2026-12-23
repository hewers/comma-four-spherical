"""Composite the three warped cameras: cabin first, wide over it, narrow on top.

Each camera fades out toward its image border, but only where a camera underneath can take over, so
coverage and brightness at the outer edges stay as they are. The narrow image also fades out above the dash
reflection at its bottom, which does not line up with the wide camera's, and its color and contrast
follow the wide image where both see the same scenery."""
import cv2
import numpy as np

FEATHER = {'e': 24, 'd': 24, 'f': 60}  # source pixels
NARROW_MAX_ROW = 600  # below this the narrow camera sees the dash reflected in the windshield
SMOOTH = .15  # share of the new color match taken per frame, against flicker
SHRINK = 8  # colors are compared on images reduced by this factor


def project(cam, sphere):
    """Pixel coordinates (u, v) of world directions, and which of them the camera sees."""
    # Basis columns are the world axes (right, down, forward) in camera coordinates,
    # so a world direction s is seen along the camera ray B s, i.e. s @ B.T in row form.
    # (Fitters go the other way: world = ray @ B.)
    x, y, z = np.moveaxis(sphere @ np.asarray(cam['basis'], dtype=sphere.dtype).T, -1, 0)
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    if cam['model'] == 'equidistant':
        angle_radius = theta
        if 'radial' in cam:
            k1, k2 = cam['radial']
            rho = np.linspace(0., 1.05*np.hypot(*cam['size'])/2/cam['focal'], 4096)
            curve = rho * (1 + k1*rho**2 + k2*rho**4)
            if np.any(np.diff(curve) <= 0):
                raise ValueError('fisheye radial model is not monotonic')
            angle_radius = np.interp(theta, curve, rho).astype(theta.dtype)
        scale = np.divide(angle_radius, r, out=np.ones_like(r), where=r > 1e-8)
        valid = theta <= np.deg2rad(cam['max_angle'])
    else:
        valid = z > 1e-6
        scale = 1 / np.maximum(z, 1e-6)
    u, v = (x*scale*cam['focal'] + cam['center'][0], y*scale*cam['focal'] + cam['center'][1])
    w, h = cam['size']
    valid &= (u >= 0) & (u < w-1) & (v >= 0) & (v < h-1)
    return (u, v), valid


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def fade(xy, mask, cam, feather, max_row=None):
    """1 inside the image, falling to 0 at its border, at the fisheye's rim and at max_row."""
    (u, v), (w, h) = xy, cam['size']
    bottom = h-1 if max_row is None else min(max_row, h-1)
    distance = np.minimum(np.minimum(u, w-1-u), np.minimum(v, bottom-v))
    if cam['model'] == 'equidistant':
        k1, k2 = cam.get('radial', (0, 0))
        rho = np.linspace(0, 2, 4096)
        rim = cam['focal']*np.interp(np.deg2rad(cam['max_angle']), rho*(1+k1*rho**2+k2*rho**4), rho)
        distance = np.minimum(distance, rim-np.hypot(u-cam['center'][0], v-cam['center'][1]))
    return np.where(mask, smoothstep(distance/feather), 0).astype(np.float32)


def robust_line(x, y, prior=20, steps=8):
    """Per-channel gain and offset with y ~ gain*x + offset, by reweighted least squares.

    Lights and nearby objects seen from two positions are outliers here, and they dominate a plain
    least-squares or mean/deviation match at night. `prior` (a variance) pulls the gain toward 1 when the
    scene has too little contrast to measure it."""
    weight = np.ones_like(x)
    for _ in range(steps):
        weight /= weight.sum(axis=0)
        mx, my = (weight*x).sum(axis=0), (weight*y).sum(axis=0)
        gain = ((weight*(x-mx)*(y-my)).sum(axis=0)+prior)/((weight*(x-mx)**2).sum(axis=0)+prior)
        gain = np.clip(gain, .6, 1.6)
        offset = my-gain*mx
        weight = 1/np.maximum(np.abs(y-gain*x-offset), 2)
    return np.stack((gain, offset))


class Compositor:
    def __init__(self, calibration, warps, blend=True, match=True):
        """`warps` is {camera: stitch.maps(calibration[camera], sphere)}."""
        self.shape = (*warps['e'][1].shape, 3)
        h, width = warps['e'][1].shape
        weight = {k: fade(xy, mask, calibration[k], FEATHER[k], NARROW_MAX_ROW if k == 'f' else None)
                  for k, (xy, mask) in warps.items()}
        # Opacity of each camera over what is already drawn. Wide against cabin is a share of both fades;
        # where only one of them sees, it is fully opaque.
        both = warps['e'][1] & warps['d'][1]
        if blend:
            share = np.divide(weight['e'], weight['e']+weight['d'], out=np.full_like(weight['e'], .5),
                              where=weight['e']+weight['d'] > 0)
            narrow = np.where(warps['e'][1] | warps['d'][1], weight['f'], warps['f'][1])
        else:
            share, narrow = np.float32(.5), warps['f'][1]
        opacity = {'d': warps['d'][1].astype(np.float32),
                   'e': np.where(both, share, warps['e'][1]).astype(np.float32),
                   'f': narrow.astype(np.float32)}
        # Work only inside each camera's bounding rectangle; the cabin is split at the seam.
        self.regions = {}
        for k in 'def':
            self.regions[k] = []
            for left, right in ((0, width//2), (width//2, width)) if k == 'd' else ((0, width),):
                sub = opacity[k][:, left:right] > 0
                ys, xs = np.flatnonzero(sub.any(axis=1)), np.flatnonzero(sub.any(axis=0))
                if len(xs):
                    roi = np.s_[ys[0]:ys[-1]+1, left+xs[0]:left+xs[-1]+1]
                    over = opacity[k][roi]
                    self.regions[k].append((roi, cv2.convertMaps(*(p[roi] for p in warps[k][0]), cv2.CV_16SC2),
                                            over.copy(), 1-over))
            if not self.regions[k]:
                raise ValueError(f'{k}: empty camera coverage')
        # Points near the narrow image's border, where the two pictures meet, and the same directions in the
        # wide image.
        self.match, self.color = match, None
        w, ch = calibration['f']['size']
        u, v = (p.ravel() for p in np.meshgrid(np.linspace(40, w-40, 48), np.linspace(30, .92*NARROW_MAX_ROW, 24)))
        near = (u < 170) | (u > w-170) | (v < 130)
        u, v = u[near], v[near]
        focal, center = calibration['f']['focal'], calibration['f']['center']
        rays = np.column_stack(((u-center[0])/focal, (v-center[1])/focal, np.ones(len(u))))
        world = rays/np.linalg.norm(rays, axis=1, keepdims=True) @ np.asarray(calibration['f']['basis'])
        (eu, ev), seen = project(calibration['e'], world)
        self.small = (w//SHRINK, ch//SHRINK)
        self.points = {k: tuple(((p[seen]+.5)/SHRINK-.5).astype(np.float32)[None] for p in xy)
                       for k, xy in (('f', (u, v)), ('e', (eu, ev)))}

    def matched(self, narrow, wide):
        f, e = (cv2.remap(cv2.resize(image, self.small, interpolation=cv2.INTER_AREA), *self.points[k],
                          cv2.INTER_LINEAR)[0].astype(np.float32) for k, image in (('f', narrow), ('e', wide)))
        ok = (f.max(axis=1) < 250) & (e.max(axis=1) < 250)  # clipped highlights carry no color
        if ok.sum() > 50:
            color = robust_line(f[ok], e[ok])
            self.color = color if self.color is None else self.color+SMOOTH*(color-self.color)
        if self.color is None:
            return narrow
        table = np.clip(np.rint(np.arange(256)[:, None]*self.color[0]+self.color[1]), 0, 255).astype(np.uint8)
        return cv2.LUT(narrow, table[:, None])

    def __call__(self, images, out=None):
        """images: {camera: H x W x 3 uint8}. Draws on `out` (black if omitted) and returns it."""
        if out is None:
            out = np.zeros(self.shape, np.uint8)
        else:
            out.fill(0)
        if self.match:
            images = {**images, 'f': self.matched(images['f'], images['e'])}
        for k in 'def':
            for roi, xy, over, under in self.regions[k]:
                layer = cv2.remap(images[k], *xy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                out[roi] = cv2.blendLinear(layer, out[roi], over, under)
        return out
