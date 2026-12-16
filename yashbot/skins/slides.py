"""Yash's molded foam slides, fitted in the G1 ankle-roll frame (+x toward the toes).

The walkthrough at 0.65 and 11.56 seconds shows the tint, open toe and curved heel cup.
The tread and hidden surfaces are inferred. Dimensions below are in mm until the final mesh.
"""
import numpy as np

FOAM = (219, 221, 174)


def _sole():
    """Transverse sections from heel to toe. Each loop runs up the outside and back under."""
    # Broad tread lands, deep sloping grooves and a rolled-up toe. All lands touch the
    # same -35 mm plane as the bottoms of the four stock contact spheres.
    phase = np.array([0, 1.6, 2.6, 7.2, 8, 8.8, 13.4, 14.4])
    x = np.r_[-86, -85.8, -85, -83, -81, (-78 + 16*np.arange(15)[:, None] + phase).ravel(),
              162, 164, 165.4, 165.9, 166]
    groove = np.interp((x + 78) % 16, phase, [0, 0, .8, 9.6, 10, 9.6, .8, 0])
    heel = np.maximum((-38-x)/48, 0)
    toe = np.maximum((x-110)/56, 0)
    radius = np.sqrt(1 - heel**2 - toe**2)
    # Narrow instep, slight inward bend toward the big toe, rounded ends.
    width = (47 + 9*np.exp(-((x-99)/64)**2) - 2*np.exp(-((x-9)/26)**2))*radius
    center = 2.1*np.exp(-((x-9)/38)**2) - 4.6*toe**2
    end = heel**4 + toe**4
    bottom = -35 + groove*(1-end)**2 + 10*end
    lip = 4.5 + 3.5*np.exp(-((x+38)/55)**2) - 3*toe

    # Inset the rim along the radius at each end, so the lip retains its thickness
    # around the toe and heel. Both halves meet on the midline at x = -86 and 166.
    def section(inset, height, midline=False):
        dx = inset*(heel-toe)
        dy = 0*x if midline else width-inset*radius
        return x+dx, dy, np.broadcast_to(height, x.shape)

    half = [section(22, bottom, True), section(10, bottom+2*end),
            section(4, bottom+.2+5*end), section(2, bottom+1.1+6*end),
            section(.5, bottom+3.5+7*end), section(0, .52*bottom+.48*lip+3*end),
            section(1, lip-5), section(2, lip-1.6), section(4.5, lip),
            section(7, lip-1.5), section(9, lip-6), section(11, -10.4),
            section(16, -12.9), section(22, -13.4, True)]
    loop = half + [(u, -v, w) for u, v, w in half[-2:0:-1]]
    return np.stack([np.stack([u, center+v, w], axis=1) for u, v, w in loop], axis=1)


def slide_mesh():
    """Join the arched strap directly to both rims, making one closed mesh per foot."""
    sole = _sole()
    rows, cols = sole.shape[:2]
    ring = np.arange(rows*cols).reshape(rows, cols)
    for tip in (ring[0], ring[-1]):
        tip[cols//2+1:] = tip[cols//2-1:0:-1]
    # Remove a strip from each rim, keeping the shared edges for the strap.
    start, end = np.searchsorted(sole[:, 0, 0], [2, 126])
    i, j = np.indices((rows-1, cols))
    cut = (i >= start) & (i < end) & (((6 <= j) & (j < 10)) | ((cols-10 <= j) & (j < cols-6)))
    a, b = ring, np.roll(ring, -1, axis=1)
    faces = [np.stack((a[:-1], b[:-1], b[1:], a[1:]), axis=-1)[~cut]]
    verts = [sole.reshape(-1, 3)]
    count = rows*cols

    # Five layers roll around the front and back of the strap. Only the inner and
    # outer surfaces run its full length. Sweep the back edge forward to clear the shin.
    angle = np.linspace(0, np.pi, 33)[None, :]
    arc = np.sin(angle)**.88
    side = np.sign(np.cos(angle))*np.abs(np.cos(angle))**.84
    rows_x = np.arange(start, end+1)
    layers = []
    for k, roll in enumerate((0, 2.2, 2.8, 2.2, 0)):
        indices = rows_x if k in (0, 4) else rows_x[[0, -1]]
        x, y, z = sole[indices, 6+k, :, None].transpose(1, 0, 2)
        inner = sole[indices, -6-k, 1, None]
        u = (x-sole[start, 0, 0]) / (sole[end, 0, 0]-sole[start, 0, 0])
        crown = 52 - 20*u + 2.5*np.sin(np.pi*u) - 1.9*k
        bridge = np.stack([x + (45*(1-u)**2 - 8*u + roll*(2*u-1))*arc,
                           .5*(y+inner) + .5*(y-inner)*side,
                           z + (crown-z)*arc], axis=-1)
        ids = np.arange(bridge.shape[0]*bridge.shape[1]).reshape(bridge.shape[:2]) + count
        count += ids.size
        verts.append(bridge.reshape(-1, 3))
        ids[:, 0], ids[:, -1] = ring[indices, 6+k], ring[indices, -6-k]
        if k in (0, 4):
            strip = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1)
            faces.append(strip.reshape(-1, 4)[:, ::-1] if k else strip.reshape(-1, 4))
        layers.append(ids[[0, -1]])
    for edge, flip in ((0, True), (1, False)):
        rim = np.array(layers)[:, edge]
        strip = np.stack((rim[:-1, :-1], rim[:-1, 1:], rim[1:, 1:], rim[1:, :-1]), axis=-1)
        faces.append(strip.reshape(-1, 4)[:, ::-1] if flip else strip.reshape(-1, 4))

    # Smooth the transitions with a short neighbor average.
    quads = np.vstack(faces)
    faces = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    used, inverse = np.unique(faces.ravel(), return_inverse=True)
    v, f = np.vstack(verts)[used], inverse.reshape(-1, 3)
    src, dst = f.ravel(), np.roll(f, -1, axis=1).ravel()
    degree = np.bincount(src)[:, None]
    for _ in range(3):
        mean = np.stack([np.bincount(src, axis[dst]) for axis in v.T], axis=1)/degree
        v += .28*(mean-v)
    v[:, 2] = np.maximum(-35, v[:, 2]-.18)
    return v*.001, f
