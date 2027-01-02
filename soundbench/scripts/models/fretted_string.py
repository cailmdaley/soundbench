"""Plucked strings that swing in two planes and can strike their frets.

Each string is a set of modes in the plane that faces the frets and the same
modes in the plane along them. The two planes are slightly out of tune, so the
motion turns slowly from one into the other. Whenever it swings far enough
toward the frets the string strikes one or several of them, and each blow puts
energy back into the high partials long after the pluck's own have died.

Lengths are in millimeters where they are heights and swings, and in shares of
the open string where they are places along it, measured from the bridge.
"""
import math
import numpy as np
from numba import njit
from soundbench.scripts.models.stiff_string import APERTURE_SIGMA

SR = 48000
TOP_HZ = 11000.
BLOCK = 32            # samples between updates of a string whose length is changing
LEAST = .02           # mm by which a playable string clears every fret beyond the finger
FRET_KEYS = {'action_mm', 'nut_mm', 'relief_mm', 'rise_mm', 'softness', 'detune_hz', 'stretch', 'dead_spots', 'aside'}
SPREADS = ('place_spread', 'angle_spread', 'swing_spread', 'release_spread')
PLUCK_KEYS = {'velocity', 'swing_mm', 'angle', 'tilt', 'width', 'release_ms', 'touch_ms', 'touch_t60', 'pull_ms', 'pick_width', 'pick_ms', 'level', 'slant', 'lean', 'reach', 'release_lean', 'width_lean'} | set(SPREADS)
PICKUP_KEYS = {'sideways', 'magnet_mm'}
HARD, SOFT = 1, 2       # a pluck's touch: 0 is the preset's own, 1 its pick, 2 the flesh of the finger or thumb
FAR = 1e9              # stands for the clearance over a fret too far below the string to have been looked at


def fret_places(count):
    return 2.**(-np.arange(1, count+1)/12)


def fret_gaps(action, nut, relief, rise, count):
    """(count+1, count) distances from the string at rest, stopped at each fret or open, down to every fret.

    action is the height of the open string over the twelfth fret, nut its
    height over the first fret, relief the depth of the neck's bow, which runs
    from the first fret to the twentieth, and rise what each fret stands above or below that line.
    """
    x = fret_places(count)
    along = np.minimum(1., (1-x)/(1-2**(-20/12)))
    top = rise-4*relief*along*(1-along)
    # The nut stands above the frets so that the open string clears the first by `nut`.
    slope = (action-nut)/(x[0]-x[11])
    line = lambda v: nut+slope*(x[0]-v)
    saddle = line(0.)
    gaps = np.full((count+1, count), np.inf)
    gaps[0] = line(x)-top
    for s in range(1, count+1):
        at, height = x[s-1], top[s-1]
        gaps[s, s:] = height+(saddle-height)*(1-x[s:]/at)-top[s:]
    return np.maximum(gaps, LEAST)


def pluck(place, length, swing, angle, width, release_ms, hz, stiffness, partials):
    """Displacement of every mode, (2, partials), as a finger lets go of the string.

    The string is pulled `swing` mm aside at `place`, over a width, at an angle
    from the plane that faces the frets. A slower release rounds the corner off.
    """
    n = np.arange(1, partials+1)
    x = place/length
    f = n*hz*np.sqrt((1+stiffness*n*n)/(1+stiffness))
    shape = 2/(n*n*np.pi**2*x*(1-x))*np.sin(n*np.pi*x)*np.exp(-.5*(n*np.pi*width/length)**2)
    shape /= np.sqrt(1+(2*np.pi*f*release_ms/1000)**2)
    return swing*np.array([shape*np.cos(angle), shape*np.sin(angle)])


@njit(cache=True, fastmath=True)
def _tune(s, hz, partials, stiffness, detune, decay_hz, decay_rate, loss, aside, extra, sr, turn, ring, omega):
    """Each mode's rotation and loss per sample at the string's present pitch; returns how many modes there are."""
    count = 0
    for n in range(partials):
        f = (n+1)*hz*math.sqrt((1+stiffness*(n+1)**2)/(1+stiffness))
        if f > TOP_HZ:
            break
        count = n+1
        for plane in range(2):
            rate = np.interp(math.log(f), decay_hz, decay_rate)*loss*(aside if plane else 1.)+extra
            w = 2*math.pi*(f+plane*detune)/sr
            keep = math.exp(-rate/sr)
            turn[s, plane, n], ring[s, plane, n], omega[s, plane, n] = keep*math.cos(w), keep*math.sin(w), w
    return count


@njit(cache=True, fastmath=True)
def _shape(count, place, out):
    for n in range(count):
        out[n] = math.sin(math.pi*(n+1)*place)


@njit(cache=True, fastmath=True)
def _fastest(q, p, omega, share, count):
    total = 0.
    for plane in range(2):
        for n in range(count):
            total += abs(share[plane])*omega[plane, n]*math.sqrt(q[plane, n]**2+p[plane, n]**2)
    return max(1.05*total, 1e-12)


@njit(cache=True, fastmath=True)
def play(events, shapes, samples, sr, opens, gaps, places, stiffness, detune, decay_hz, decay_rate, aside,
         taps, apertures, weights, sideways, magnet, stretch, tilt, partials, give):
    """(strings' owners, samples) of pickup signal.

    events: time, kind (0 pluck, 1 damp, 2 change of pitch, 3 pull), string, owner,
    pitch, damping, token, ramp samples. A damp's damping is the rate it adds;
    a note's is how many times faster than the string's own rate all its modes
    die away. shapes[event] holds a pluck's
    starting displacement of every mode in both planes, added to whatever
    motion the string still has. A damp with token -1 applies to whichever note
    is on the string. A change of pitch with a damping rate of -1 is a slide: it
    keeps the note's owner, token and damping. Otherwise it is a new note, and its
    shape is added. A pull is the finger drawing the string aside to its shape in
    ramp samples, just before the pluck that lets it go. aside: how fast the second
    plane's motion dies away against the first's.
    """
    lanes, frets = len(opens), len(places)
    n_taps = len(taps)
    owners = int(events[:, 3].max())+1 if len(events) else 1
    out = np.zeros((owners, samples))
    q, p = np.zeros((lanes, 2, partials)), np.zeros((lanes, 2, partials))
    turn, ring, omega = np.zeros((lanes, 2, partials)), np.zeros((lanes, 2, partials)), np.zeros((lanes, 2, partials))
    phi, tap = np.zeros((lanes, frets, partials)), np.zeros((lanes, n_taps, partials))
    tap_v0 = np.zeros((lanes, n_taps, partials))
    tap_v1 = np.zeros((lanes, n_taps, partials))
    tap_u0 = np.zeros((lanes, n_taps, partials))
    tap_u1 = np.zeros((lanes, n_taps, partials))
    rw = np.zeros(partials)
    n2 = np.empty(partials)
    for n in range(partials):
        n2[n] = (n + 1.0) * (n + 1.0)
    matrix, gap = np.zeros((lanes, frets, frets)), np.zeros((lanes, frets))
    first = np.zeros(lanes, np.int64)
    count = np.zeros(lanes, np.int64)
    active_c = np.zeros(lanes, np.int64)
    stretch_coeff = np.zeros(lanes)
    pitch, start_pitch, target = opens.copy(), opens.copy(), opens.copy()
    ramp_start, ramp = np.zeros(lanes), np.ones(lanes)
    owner, token = np.zeros(lanes, np.int64), np.full(lanes, -1, np.int64)
    loss = np.ones(lanes)
    extra, alive, stale = np.zeros(lanes), np.zeros(lanes, np.bool_), np.ones(lanes, np.bool_)
    force = np.zeros(frets)
    share = np.array([math.cos(tilt), math.sin(tilt)])            # of each plane's swing that faces the frets
    across = np.array([-math.sin(tilt), math.cos(tilt)])
    heard = share+sideways*across
    sh0, sh1 = share[0], share[1]
    hd0, hd1 = heard[0], heard[1]
    down = np.zeros(frets)
    rest = np.zeros((lanes, frets), np.int64)     # the first sample at which the string could reach each fret
    pulled, pull_start, pull = np.zeros((lanes, 2, n_taps)), np.zeros(lanes), np.zeros(lanes)
    puller = np.zeros(lanes, np.int64)
    fastest = np.zeros(lanes)                     # farthest any point of it can move toward the frets in one sample
    checked = np.full(lanes, -(1 << 40), np.int64)
    i = 0
    for t in range(samples):
        while i < len(events) and events[i, 0] <= t:
            ev = events[i]
            kind, s = int(ev[1]), int(ev[2])
            if kind == 0:
                pitch[s] = start_pitch[s] = target[s] = ev[4]
                ramp[s], ramp_start[s] = 1, t
                q[s] += shapes[i]
                loss[s] = ev[5]
                owner[s], token[s], extra[s], alive[s], stale[s] = int(ev[3]), int(ev[6]), 0, True, True
            elif kind == 1:
                if token[s] == int(ev[6]) or ev[6] < 0:
                    extra[s] = max(extra[s], ev[5])
                    stale[s] = True
            elif kind == 2:
                start_pitch[s], target[s] = pitch[s], ev[4]
                ramp_start[s], ramp[s] = t, max(1., ev[7])
                if ev[5] >= 0:
                    owner[s], token[s], extra[s], loss[s] = int(ev[3]), int(ev[6]), 0, ev[5]
                    q[s] += shapes[i]
                    alive[s] = True
                stale[s] = True
            elif kind == 3:
                length = 2**(-(ev[4]-opens[s])/12)
                pull_start[s], pull[s], puller[s] = t, max(1., ev[7]), int(ev[3])
                for k in range(n_taps):
                    pulled[s, :, k] = 0
                    for n in range(partials):
                        f = math.sin(math.pi*(n+1)*taps[k]/length)
                        pulled[s, 0, k] += f*(sh0*shapes[i, 0, n]+sh1*shapes[i, 1, n])
                        pulled[s, 1, k] += f*(hd0*shapes[i, 0, n]+hd1*shapes[i, 1, n])
            rest[s], checked[s] = t, t-256
            i += 1
        for s in range(lanes):
            if pull[s] > 0:
                x = math.pi*(t-pull_start[s])/pull[s]
                if x < math.pi:
                    for k in range(n_taps):
                        u = .5*(1-math.cos(x))*pulled[s, 0, k]
                        v = .5*math.pi/pull[s]*math.sin(x)*pulled[s, 1, k]
                        if magnet > 0:
                            v *= (1+u/magnet)**-3 if u > -.8*magnet else 125.
                        out[puller[s], t] += weights[k]*v
                else:
                    pull[s] = 0
            if not alive[s]:
                continue
            if (t & 31) == 0 or stale[s]:
                x = min(1., (t-ramp_start[s])/ramp[s])
                wanted = start_pitch[s]+x*x*(3-2*x)*(target[s]-start_pitch[s])
                if stale[s] or abs(wanted-pitch[s]) > 1e-6:
                    rest[s], checked[s] = t, t-256
                    pitch[s], stale[s] = wanted, False
                    hz = 440*2**((pitch[s]-69)/12)
                    count[s] = c = _tune(s, hz, partials, stiffness[s], detune[s], decay_hz, decay_rate[s], loss[s], aside, extra[s], sr, turn, ring, omega)
                    active_c[s] = c
                    stretch_coeff[s] = 0.5 * stretch[s] * 4.0 ** ((pitch[s] - opens[s]) / 12.0)
                    for n in range(c, partials):
                        q[s, 0, n] = q[s, 1, n] = p[s, 0, n] = p[s, 1, n] = 0.0
                    length = 2**(-(pitch[s]-opens[s])/12)
                    stop = min(max(int(round(pitch[s]-opens[s])), 0), frets)
                    first[s] = stop
                    for j in range(stop, frets):
                        gap[s, j] = gaps[stop, j]
                        _shape(c, places[j]/length, phi[s, j])
                    for n in range(c):
                        rw[n] = (sh0*sh0*ring[s, 0, n]/omega[s, 0, n]
                                 + sh1*sh1*ring[s, 1, n]/omega[s, 1, n])
                    for a in range(stop, frets):
                        pa = phi[s, a]
                        for b in range(a, frets):
                            pb = phi[s, b]
                            acc = 0.0
                            for n in range(c):
                                acc += pa[n] * pb[n] * rw[n]
                            matrix[s, a, b] = acc
                            matrix[s, b, a] = acc
                    for k in range(n_taps):
                        _shape(c, taps[k]/length, tap[s, k])
                        ap_fac = -0.5 * (math.pi * apertures[k] / length) ** 2
                        for n in range(c):
                            tv = tap[s, k, n] * math.exp(ap_fac * n2[n])
                            tap[s, k, n] = tv
                            tap_v0[s, k, n] = tv * hd0 * omega[s, 0, n]
                            tap_v1[s, k, n] = tv * hd1 * omega[s, 1, n]
                            tap_u0[s, k, n] = tv * sh0
                            tap_u1[s, k, n] = tv * sh1
                    level = 0.0
                    for n in range(c):
                        level += abs(q[s, 0, n])+abs(q[s, 1, n])+abs(p[s, 0, n])+abs(p[s, 1, n])
                    if level < 1e-9:
                        alive[s] = False
                        continue
            c = count[s]
            ac = active_c[s]
            q0, p0 = q[s, 0], p[s, 0]
            q1, p1 = q[s, 1], p[s, 1]
            t0, r0 = turn[s, 0], ring[s, 0]
            t1, r1 = turn[s, 1], ring[s, 1]
            sc = stretch_coeff[s]
            if sc > 0.0:
                longer = 0.0
                for n in range(ac):
                    x0, y0 = q0[n], p0[n]
                    nx0 = t0[n]*x0 + r0[n]*y0
                    ny0 = t0[n]*y0 - r0[n]*x0
                    q0[n], p0[n] = nx0, ny0
                    x1, y1 = q1[n], p1[n]
                    nx1 = t1[n]*x1 + r1[n]*y1
                    ny1 = t1[n]*y1 - r1[n]*x1
                    q1[n], p1[n] = nx1, ny1
                    longer += n2[n] * (nx0*nx0 + nx1*nx1)
                longer *= sc
                w0, w1 = omega[s, 0], omega[s, 1]
                for n in range(ac):
                    p0[n] -= longer * w0[n] * q0[n]
                    p1[n] -= longer * w1[n] * q1[n]
            else:
                for n in range(ac):
                    x0, y0 = q0[n], p0[n]
                    q0[n], p0[n] = t0[n]*x0 + r0[n]*y0, t0[n]*y0 - r0[n]*x0
                    x1, y1 = q1[n], p1[n]
                    q1[n], p1[n] = t1[n]*x1 + r1[n]*y1, t1[n]*y1 - r1[n]*x1
            if t - checked[s] >= 256:
                # Trim decayed upper modes and retire completely silent strings.
                while ac > 0 and (abs(q0[ac - 1]) + abs(p0[ac - 1]) + abs(q1[ac - 1]) + abs(p1[ac - 1])) < 1e-13:
                    ac -= 1
                active_c[s] = ac
                level = 0.0
                for n in range(ac):
                    level += abs(q0[n]) + abs(p0[n]) + abs(q1[n]) + abs(p1[n])
                if level < 1e-9:
                    alive[s] = False
                    continue
                fastest[s], checked[s] = _fastest(q[s], p[s], omega[s], share, ac), t
            # What lies below a fret's top is pushed back up to it. The blows add up along the string.
            struck = False
            fs = first[s]
            inv_fastest = 1.0 / fastest[s]
            for j in range(fs, frets):
                force[j] = 0.0
                if t < rest[s, j]:
                    down[j] = FAR
                    continue
                d = 0.0
                f = phi[s, j]
                for n in range(ac):
                    d += f[n]*(sh0*q0[n] + sh1*q1[n])
                dj = d + gap[s, j]
                down[j] = dj
                if dj < 0.0:
                    struck = True
                    rest[s, j] = t
                else:
                    step = dj * inv_fastest
                    rest[s, j] = t + (256 if step >= 256.0 else int(step))
            if struck:
                # A blow at one fret can press the string onto any other and re-excite upper modes.
                ac = c
                active_c[s] = c
                for j in range(fs, frets):
                    if down[j] == FAR:
                        d = 0.0
                        f = phi[s, j]
                        for n in range(c):
                            d += f[n]*(sh0*q0[n] + sh1*q1[n])
                        down[j] = d + gap[s, j]
                    rest[s, j] = t
                checked[s] = t-256
                for _ in range(12):
                    for j in range(fs, frets):
                        r = down[j]
                        for k in range(fs, frets):
                            if force[k] > 0.0:
                                r += matrix[s, j, k]*force[k]
                        nv = force[j] - r/(matrix[s, j, j]*(1.0+give))
                        force[j] = nv if nv > 0.0 else 0.0
                for j in range(fs, frets):
                    fj = force[j]
                    if fj > 0.0:
                        f = phi[s, j]
                        for plane in range(2):
                            qs, ps, a, b, w = q[s, plane], p[s, plane], turn[s, plane], ring[s, plane], omega[s, plane]
                            sfj = share[plane] * fj
                            for n in range(c):
                                kick = sfj * f[n] / w[n]
                                qs[n] += b[n]*kick
                                ps[n] += a[n]*kick
            own_s = owner[s]
            if magnet > 0.0:
                inv_mag = 1.0 / magnet
                neg_lim = -0.8 * magnet
                for k in range(n_taps):
                    u = 0.0
                    v = 0.0
                    tv0, tv1 = tap_v0[s, k], tap_v1[s, k]
                    tu0, tu1 = tap_u0[s, k], tap_u1[s, k]
                    for n in range(ac):
                        v += tv0[n]*p0[n] + tv1[n]*p1[n]
                        u += tu0[n]*q0[n] + tu1[n]*q1[n]
                    if u > neg_lim:
                        d_m = 1.0 + u * inv_mag
                        v /= d_m * d_m * d_m
                    else:
                        v *= 125.0
                    out[own_s, t] += weights[k] * v
            else:
                for k in range(n_taps):
                    v = 0.0
                    tv0, tv1 = tap_v0[s, k], tap_v1[s, k]
                    for n in range(ac):
                        v += tv0[n]*p0[n] + tv1[n]*p1[n]
                    out[own_s, t] += weights[k] * v
    return out


def check(c):
    """Raise ValueError unless a preset's frets, pluck, pickup and strings tables describe playable strings."""
    f, k, p, s = c['frets'], c['pluck'], c['pickup'], c['strings']
    if set(f) != FRET_KEYS or set(k) != PLUCK_KEYS or not PICKUP_KEYS <= set(p) or 'stiffness' not in s:
        raise ValueError('incomplete frets, pluck, pickup or strings')
    if min(f['action_mm'], f['nut_mm'], f['softness']) <= 0 or f['relief_mm'] < 0 or not 12 <= len(f['rise_mm']) <= s['max_fret'] or f['detune_hz'] < 0 or not 0 <= f['dead_spots'] <= 1 or not .05 <= f['aside'] <= 5 or not 0 <= f['stretch'] <= .02:
        raise ValueError('invalid frets')
    if len({len(k[n]) for n in ('velocity', 'swing_mm', 'release_ms', 'angle', 'reach')}) != 1 or np.any(np.diff(k['velocity']) <= 0) or min(k['swing_mm']+k['release_ms']+k['reach']) <= 0:
        raise ValueError('invalid pluck swings')
    if min(k[n] for n in ('width', 'touch_ms', 'touch_t60', 'pull_ms', 'pick_width', 'pick_ms', 'level')) <= 0 or p['magnet_mm'] <= 0:
        raise ValueError('invalid pluck or pickup')
    if not all(0 <= k[n] <= 1.5 for n in SPREADS) or not all(-.5 <= k[n] <= .5 for n in ('slant', 'lean')) or not -1.5 <= k['release_lean'] <= .5 or not -1 <= k['width_lean'] <= 1:
        raise ValueError('invalid pluck spread')


def _along(velocity, table, values):
    """values at a velocity, on straight lines through the table and on past its last entry."""
    if velocity > table[-1] and len(table) > 1:
        return values[-1]+(values[-1]-values[-2])*(velocity-table[-1])/(table[-1]-table[-2])
    return np.interp(velocity, table, values)


def _schedule(rows, c, stroke, opens, partials):
    """Rows and starting shapes for `play` from an instrument's 11-column events, already in order.

    No two plucks are alike: each one's place, direction, swing and release are
    drawn around the preset's own, as widely as its spreads say. Each
    place on the neck also keeps its own share of dead spots: how much faster
    notes die there.
    """
    s, x, k, f = c['strings'], c['excitation'], c['pluck'], c['frets']
    rate = lambda t60: math.log(1000)/t60
    none = np.zeros((2, partials))
    out = []
    for at, kind, lane, owner, pitch, velocity, ramp, _, position, hardness, token in rows:
        kind, lane = int(kind), int(lane)
        if kind in (1, 5):
            t60 = hardness or (s['release_t60'] if kind == 1 else s['choke_t60'])
            out.append(([at, 1, lane, owner, 0, rate(t60), token, 0], none))
            continue
        if kind == 2:
            out.append(([at, 2, lane, owner, pitch, -1, token, ramp], none))
            continue
        fret = pitch-opens[lane]
        length = 2**(-fret/12)
        by_place, by_angle, by_swing, by_release = np.random.default_rng([c['engine']['seed'], int(token), lane]).normal(size=4)
        dead = math.exp(f['dead_spots']*np.random.default_rng([c['engine']['seed'], lane, round(fret)]).normal())
        # The hand lies across the strings at a slant, so each is plucked at its own distance from
        # the bridge, and leans on some more than on others. A thick string bends less sharply than a thin one.
        along = lambda values: _along(velocity, k['velocity'], values)
        place = min((position or x['position']*along(k['reach'])*math.exp(k['slant']*(len(opens)-1-lane)))*math.exp(by_place*k['place_spread']), .45*length)
        swing = math.exp(along(np.log(k['swing_mm']))+by_swing*k['swing_spread']+k['lean']*(len(opens)-1-lane))*min(1., max(velocity, 1)/k['velocity'][0])*stroke.get(kind, 1.)
        width = k['pick_width'] if hardness == HARD else k['width']*math.exp(k['width_lean']*(len(opens)-1-lane))*(2 if hardness == SOFT else 1)
        release = (k['pick_ms'] if hardness == HARD else (2 if hardness == SOFT else 1)*math.exp(along(np.log(k['release_ms']))+k['release_lean']*(len(opens)-1-lane)))*math.exp(by_release*k['release_spread'])
        shape = pluck(place, length, swing, along(k['angle'])+by_angle*k['angle_spread']-k['tilt'], width, release,
                      440*2**((pitch-69)/12), s['stiffness'][lane]*2**(fret/6), partials)
        if kind in (3, 4):
            out.append(([at, 2, lane, owner, pitch, dead, token, ramp], shape))
            continue
        # The finger comes to rest on the string just before it plucks.
        out.append(([max(0, at-k['touch_ms']*SR/1000), 1, lane, owner, 0, rate(k['touch_t60']), -1, 0], none))
        draw = min(at, k['pull_ms']*SR/1000)
        out.append(([at-draw, 3, lane, owner, pitch, 0, token, draw], shape))
        out.append(([at, 0, lane, owner, pitch, dead, token, 0], shape))
        if kind in (6, 7):
            wait, t60 = (.006, .018) if kind == 6 else (.025, .13)
            out.append(([at+round(wait*SR), 1, lane, owner, 0, rate(t60), token, 0], none))
    out.sort(key=lambda e: e[0][0])
    return np.array([e[0] for e in out], float), np.array([e[1] for e in out])


def render(rows, samples, owners, c, stroke):
    """(owners, samples) that the pickups of preset `c` hear. stroke: how hard each kind of attack is against a full pluck."""
    s, p, k, f = c['strings'], c['pickup'], c['pluck'], c['frets']
    out = np.zeros((owners, samples))
    if not len(rows):
        return out
    opens, count = np.array(s['open_midi'], float), len(f['rise_mm'])
    partials = int(TOP_HZ/(440*2**((min(opens)-69)/12)))
    events, shapes = _schedule(rows, c, stroke, opens, partials)
    lanes = len(opens)
    heard = play(events, shapes, samples, SR, opens,
        fret_gaps(f['action_mm'], f['nut_mm'], f['relief_mm'], np.array(f['rise_mm'], float), count), fret_places(count),
        np.array(s['stiffness'], float), np.full(lanes, float(f['detune_hz'])),
        np.log(np.array(s['decay_hz'], float)), math.log(1000)/np.array(s['decay_t60'], float), float(f['aside']),
        np.array(p['position'], float), APERTURE_SIGMA*np.array(p['aperture'], float), np.array(p['weight'], float)/sum(p['weight']),
        float(p['sideways']), float(p['magnet_mm']), np.full(lanes, float(f['stretch'])), float(k['tilt']), partials, float(f['softness']))
    out[:len(heard)] = k['level']*heard
    return out
