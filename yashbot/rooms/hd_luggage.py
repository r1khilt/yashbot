"""Bags at the two ends of the bunk, from the 39 s and 62 s passes."""
import numpy as np

from .hd_toiletries import _Item
from .yash_room import _mat


def _duffel(spec, w, name, origin, width, depth, height, fabric):
    """Slumped nylon panels, gathered lid, compression webbing and two carry loops."""
    bag = _Item(spec, w, name, *origin)
    t = np.linspace(-np.pi, np.pi, 81, endpoint=False)
    u = np.linspace(0, 1, 35)[:, None]
    # Wrap a rectangular gusset around the rounded base, narrower toward
    # the zipper. Vary the folds continuously over each end of the bag.
    a, b = np.cos(t), np.sin(t)
    scale = (a**3 * np.sign(a) + abs(b)**3) ** (-1/3)
    edge = 1 - .29*u**4 - .066*(1-u)**9
    wrinkles = np.sin(np.pi*u)*(.048*np.cos(12*t+11*u) + .036*np.sin(8*t-18*u))
    x = width * a * scale * (edge + wrinkles)
    y = depth * b * scale * (edge + .46*wrinkles)
    z = height * u * (1 + .046*np.cos(6*t+1.6*u) - .08*np.sin(t)**2)
    skin = np.stack([x, y, z], -1)
    lid = skin[-1:] * np.array([.027, .961, 1.005])
    bag.mesh(np.concatenate([skin, lid]), fabric)
    bag.trim(lid[0, :41].tolist(), (3, 3), "yr_charcoal")
    for band in (-1, 1):
        j = 40 + 8*band
        k = -8 if band == -1 else 8
        front = skin[:, j] * [1.019, 1, 1]
        back = skin[:, k] * [1.019, 1, 1]
        for line in (front, back):
            bag.trim(line.tolist(), (3.5, 10), "yr_chair_black")
        # Woven handles descend onto the two webbing bands.
        loop = np.array([front[-1], [width*.65, band*depth*.55, height*1.18],
                         [width*.08, band*depth*.58, height*1.23],
                         [-width*.70, band*depth*.54, height*1.15], back[-1]])
        bag.trim(loop.tolist(), (5, 8), "yr_black_cloth")
    bag.contact(width*.00097, depth*.00098, height*.001)
    return bag


def build_luggage(spec, w):
    _mat(spec, "hd_bag_cloth", [.047, .097, .102, 1], specular=.09)
    _mat(spec, "hd_case_shell", [.15, .161, .18, 1], specular=.47, shininess=.76)
    bag = _duffel(spec, w, "corner_duffel", (1.932, -1.415, 0), 104, 251, 405, "hd_bag_cloth")
    # A white towel is pulled partway through one loop next to the cart.
    rag = _Item(spec, bag.body, "duffel_towel", 1.928, -1.254, .416)
    t = np.linspace(0, 2*np.pi, 59, endpoint=False)
    u = np.linspace(-1, 1, 31)[:, None]
    x = u*102
    y = (54+6*np.cos(6*t-2*u))*np.cos(t) + 5*np.sin(9*u)
    z = (26+8*np.cos(9*t+4*u))*np.sin(t) + 55-119*u**4 + 5*np.sin(4*u)
    rag.mesh(np.stack(np.broadcast_arrays(x, y, z), -1), "yr_white_cloth")
    rag.contact(.082, .058, .079)

    case = _Item(spec, w, "suitcase", 1, 1.69, 0)
    # Fine embossed bands run all the way round the hard shell.
    profile = [(42, 1, 1), (42, 67, 115), (49, 81, 126), (73, 90, 138)]
    for i in range(10):
        at = 90+54*i
        profile.extend((at+h, 91-r, 138-r) for h, r in ((0, 0), (7, 5), (12, 5), (17, 0)))
    profile.extend([(609, 90, 138), (631, 86, 133), (644, 75, 120), (646, 1, 1)])
    case.shell(profile, "hd_case_shell", power=5)
    case.trim([(0, -134, 586), (0, -134, 650), (0, 134, 650), (0, 134, 586)], (3, 6), "yr_black_matte")
    for x in (-.056, .056):
        for y in (-.107, .107):
            for dx in (-.011, .011):
                case.local.cyl((x+dx-.006, y, .022), (x+dx+.006, y, .022), .022, "yr_chair_black", "vis")
            case.local.cyl((x, y, .022), (x, y, .054), .012, "yr_brushed", "vis")
    case.contact(.092, .14, .646)
    _duffel(spec, w, "window_bag", (1, 1.69, .646), 95, 143, 194, "yr_red")
