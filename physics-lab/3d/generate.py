#!/usr/bin/env python3
# TIWIZI 3D / LAB3 generator: builds the MuJoCo 3.3.7 scenes, runs rollouts with learned parameters, and evaluates them.
# Research prototype. The "real" tracks come from MuJoCo using hidden sampled parameters. Nothing here has been checked against the real world.
import json, math, pickle
import numpy as np
import mujoco
from learning import fit, measure, infer

FAM = ['impact', 'glance', 'loft', 'tip', 'ramp', 'gate']
DT, NF, PF, TP, G = 1.0 / 600, 61, 3, 0.10, 9.81  # 20 steps per frame gives 30 Hz; 3 frames = 0.10 s of push
PRIOR = [0.29, 0.35]
RGBA = {'A': '0.10 0.66 0.62 1', 'B': '1 0.55 0.10 1'}
SFR = 'friction="0.06 0.004 0.0008"'
VLEV = {'impact': [.6, 1., 1.4, 1.9, 2.4], 'glance': [.6, 1., 1.4, 1.9, 2.4], 'loft': [1.2, 1.5, 1.8, 2.1, 2.4],
        'tip': [.4, .7, 1., 1.4, 1.9], 'ramp': [.2, .5, .8, 1.2, 1.7], 'gate': [.6, 1., 1.4, 1.9, 2.4]}
LIMITS = ["The real tracks are MuJoCo runs with sampled hidden parameters. They have not been validated against physical hardware.",
          "measure() is a nonrotating 1D sliding fixture. It identifies only mass and Coulomb friction, not inertia, mass distribution (the top-heavy tip block), restitution, rolling resistance or contact stiffness.",
          "Truth and prediction use the same solver and contact model, so the error reflects parameter estimation only, not model mismatch.",
          "MuJoCo combines friction with max(): A-B contact uses max(muA,muB), and statics/floor at 0.06 never dominate. Torsional and rolling coefficients are fixed constants.",
          "Contact interaction checks are sampled at 120 Hz. Force levels come from estimates, so a success/failure spread is not guaranteed."]
R5 = lambda x: [round(float(v), 5) for v in x]
S = lambda x: ' '.join('%.6f' % float(v) for v in x)


def dims(rng, shape, tall=False):
    if shape == 'sphere':
        d = rng.uniform(.08, .13); return [d, d, d]
    if shape == 'cylinder':
        d = rng.uniform(.08, .12); return [d, d, rng.uniform(.08, .155)]
    if tall:
        return [rng.uniform(.075, .09), rng.uniform(.075, .09), rng.uniform(.14, .155)]
    return [rng.uniform(.08, .155), rng.uniform(.08, .14), rng.uniform(.08, .13)]


def geoms(o, p, tall):
    m, mu = p; s = o['size']
    fr = 'friction="%.5f 0.004 0.0008" condim="6" rgba="%s"' % (mu, RGBA[o['name']])
    if o['shape'] == 'sphere':
        return '<geom type="sphere" size="%.5f" mass="%.6f" %s/>' % (s[0] / 2, m, fr)
    if o['shape'] == 'cylinder':
        return '<geom type="cylinder" size="%.5f %.5f" mass="%.6f" %s/>' % (s[0] / 2, s[2] / 2, m, fr)
    if tall:  # top-heavy: upper half holds 70% of the mass, body origin stays at the geometric center
        h = s[2] / 4
        return ''.join('<geom type="box" pos="0 0 %.5f" size="%.5f %.5f %.5f" mass="%.6f" %s/>'
                       % (z, s[0] / 2, s[1] / 2, h, m * w, fr) for z, w in ((-h, .3), (h, .7)))
    return '<geom type="box" size="%s" mass="%.6f" %s/>' % (S([v / 2 for v in s]), m, fr)


def build(sc, ip, pa, pb):
    st = ''.join('<geom name="s%d" type="box" size="%s" pos="%s" quat="%s" %s/>'
                 % (i, S([v / 2 for v in s['size']]), S(s['pose'][:3]), S(s['pose'][3:]), SFR) for i, s in enumerate(sc['static']))
    bd = ''.join('<body name="%s" pos="%s" quat="%s"><freejoint/>%s</body>'
                 % (o['name'], S(ip[o['name']][0]), S(ip[o['name']][1]), geoms(o, p, ip['tall'] and o['name'] == 'A'))
                 for o, p in zip(sc['objects'], (pa, pb)))
    xml = ('<mujoco><option timestep="%r" gravity="0 0 -9.81" integrator="implicitfast"/><worldbody>'
           '<geom name="floor" type="plane" size="2 2 .05" %s/>%s%s</worldbody></mujoco>') % (DT, SFR, st, bd)
    return mujoco.MjModel.from_xml_string(xml)


def make_scene(i):
    fam, k = FAM[i % 6], i // 6
    rng = np.random.default_rng(91000 + i)
    tall = fam == 'tip'
    sA = 'box' if tall else str(rng.choice(['box', 'cylinder'] if fam == 'ramp' else ['box', 'cylinder', 'sphere']))
    sB = str(rng.choice(['box', 'cylinder', 'sphere']))
    if i == 0: sA, sB = 'box', 'cylinder'
    A = {'name': 'A', 'shape': sA, 'size': R5(dims(rng, sA, tall)), 'truth': R5([rng.uniform(.10, .48), rng.uniform(.12, .58)])}
    B = {'name': 'B', 'shape': sB, 'size': R5(dims(rng, sB)), 'truth': R5([rng.uniform(.10, .48), rng.uniform(.12, .58)])}
    hA, hB, zA, zB = A['size'][0] / 2, B['size'][0] / 2, A['size'][2] / 2, B['size'][2] / 2
    y0, xA = rng.uniform(-.15, .15), rng.uniform(-.55, -.40)
    I = [1., 0., 0., 0.]; pA, qA, st, dv, pl, meta, slope = [xA, y0, zA], I, [], [1., 0., 0.], [0., 0., 0.], {}, 0.
    if fam == 'impact':
        gap = rng.uniform(.12, .32); pB = [xA + hA + gap + hB, y0 + rng.uniform(-.01, .01), zB]; meta['gap'] = gap
    elif fam == 'glance':
        gap = rng.uniform(.12, .28); dx = hA + gap + hB
        dy = rng.choice([-1, 1]) * rng.uniform(.45, .7) * (A['size'][1] + B['size'][1]) / 2
        pB = [xA + dx, y0 + dy, zB]; an = .5 * math.atan2(dy, dx); dv = [math.cos(an), math.sin(an), 0.]; meta['offset'] = dy
    elif fam == 'loft':
        th = math.radians(rng.uniform(45, 55)); pB = [xA + rng.uniform(.30, .40), y0, zB]
        dv = [math.cos(th), 0., math.sin(th)]; meta['angleDeg'] = math.degrees(th)
    elif fam == 'tip':
        pB = [xA + hA + rng.uniform(.05, .09) + hB, y0, zB]; pl = [-hA, 0., .4 * A['size'][2]]; meta['pushHeight'] = .9 * A['size'][2]
    elif fam == 'ramp':
        a = math.radians(rng.uniform(13, 19)); L, W, T = rng.uniform(.45, .55), .3, .04
        cx = -.35 + rng.uniform(-.05, .05); zc = L / 2 * math.sin(a) - T / 2 * math.cos(a) + .003
        xa, nr, c = np.array([math.cos(a), 0, -math.sin(a)]), np.array([math.sin(a), 0, math.cos(a)]), np.array([cx, y0, zc])
        qA = [math.cos(a / 2), 0., math.sin(a / 2), 0.]; st = [{'shape': 'box', 'size': [L, W, T], 'pose': list(c) + qA}]
        pA = list(c + (-L / 2 + hA + .03) * xa + (T / 2 + zA) * nr); foot = cx + L / 2 * math.cos(a) + T / 2 * math.sin(a)
        pB = [foot + rng.uniform(.10, .22) + hB, y0 + rng.uniform(-.02, .02), zB]; dv = list(xa); slope = a
        meta['slopeDeg'] = math.degrees(a)
    else:
        wy = A['size'][1]; clr = rng.uniform(.025, .05); gx = xA + hA + rng.uniform(.14, .22); off = (wy + clr) / 2 + .02
        st = [{'shape': 'box', 'size': [.04, .04, .16], 'pose': [gx, y0 + s * off, .08] + I} for s in (-1, 1)]
        pA = [xA, y0 + rng.choice([-1, 1]) * rng.uniform(.25, .8) * clr, zA]; an = rng.uniform(-.06, .06)
        dv = [math.cos(an), math.sin(an), 0.]; pB = [gx + .02 + rng.uniform(.10, .20) + hB, y0 + rng.uniform(-.02, .02), zB]
        meta['opening'] = wy + clr
    pw = np.zeros(3); mujoco.mju_rotVecQuat(pw, np.array(pl, float), np.array(qA, float))
    sc = {'id': i + 1, 'family': fam, 'title': '%s %d: %s -> %s' % (fam.capitalize(), k + 1, sA, sB),
          'push': {'point': R5(np.array(pA) + pw), 'local': R5(pl), 'dir': R5(dv)},
          'meta': {m: round(float(v), 4) for m, v in meta.items()}, 'objects': [A, B], 'static': st}
    return sc, {'A': (pA, qA), 'B': (pB, I), 'tall': tall, 'pl': pl, 'dv': dv, 'slope': slope}


def forces(fam, mA, muA, dv, slope):
    out = []
    for v in VLEV[fam]:  # target launch speed; uses ESTIMATES only
        if fam == 'loft': F = mA * (v / TP + G * dv[2])
        elif fam == 'ramp': F = mA * (v / TP + max(0., muA * G * math.cos(slope) - G * math.sin(slope)))
        else: F = mA * (v / TP + muA * G)
        out.append({'force': round(F, 4), 'vector': R5([F * c for c in dv])})
    return out


def simulate(m, pl, F):
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    a, b = m.body('A').id, m.body('B').id
    ga = {g for g in range(m.ngeom) if m.geom_bodyid[g] == a}; gb = {g for g in range(m.ngeom) if m.geom_bodyid[g] == b}
    gs = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE}
    inf = {'pen': float(d.contact.dist.min()) if d.ncon else 0., 'ts': False, 'tab': False, 'v': 0., 'z': 9., 'nan': False}

    def chk():
        for x, y in zip(d.contact.geom1, d.contact.geom2):
            s = {int(x), int(y)}
            if s & ga and s & gs: inf['ts'] = True
            if s & ga and s & gb: inf['tab'] = True
    pose = lambda: R5(np.concatenate((d.xpos[a], d.xquat[a], d.xpos[b], d.xquat[b])))
    tr, F, pl = [pose()], np.array(F, float), np.array(pl, float)
    for fr in range(NF - 1):
        for _ in range(4):
            if fr < PF:  # push at a point fixed in the body; torque taken about the CoM (offset point gives tip torque)
                for _ in range(5):
                    r = d.xpos[a] + d.xmat[a].reshape(3, 3) @ pl - d.xipos[a]
                    d.xfrc_applied[a] = np.concatenate((F, np.cross(r, F))); mujoco.mj_step(m, d)
            else:
                d.xfrc_applied[a] = 0; mujoco.mj_step(m, d, 5)
            chk()
        p = pose()
        if not np.all(np.isfinite(p)):
            inf['nan'] = True; tr += [tr[-1]] * (NF - len(tr)); break
        tr.append(p)
        inf['v'] = max(inf['v'], float(np.linalg.norm(d.qvel[0:3])), float(np.linalg.norm(d.qvel[6:9])))
        inf['z'] = min(inf['z'], float(d.xpos[a][2]), float(d.xpos[b][2]))
    inf['warn'] = sum(int(d.warning[w].number) for w in range(8))
    return tr, inf


def err(r, p):
    return 500. * (np.linalg.norm(np.subtract(r[-1][0:3], p[-1][0:3])) + np.linalg.norm(np.subtract(r[-1][7:10], p[-1][7:10])))


def main():
    model, fm = fit()
    with open('model.pkl', 'wb') as fh: pickle.dump(model, fh)
    print('fit done:', json.dumps(fm, default=str)[:300])
    scenes, E, P, fails, mE, fE = [], [], [], [], [], []
    fam = {f: [0, 0., 0.] for f in FAM}; worst = (0., 0, 0)
    for i in range(72):
        sc, ip = make_scene(i)
        for j, o in enumerate(sc['objects']):
            o['obs'] = R5(measure(list(o['truth']), 7919 * (i + 1) + j))
            e = infer(model, o['obs']); o['est'] = R5([max(float(e[0]), .02), max(float(e[1]), .01)])
            mE.append(1000 * abs(o['est'][0] - o['truth'][0])); fE.append(abs(o['est'][1] - o['truth'][1]))
        A, B = sc['objects']
        mods = {k: build(sc, ip, pa, pb) for k, pa, pb in
                (('real', A['truth'], B['truth']), ('pred', A['est'], B['est']), ('prior', PRIOR, PRIOR))}
        m0 = mods['real']; d0 = mujoco.MjData(m0); mujoco.mj_forward(m0, d0); sc['static'] = []
        for g in range(m0.ngeom):  # static poses read back from compiled MuJoCo world frame
            if m0.geom_bodyid[g] == 0 and m0.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                q = np.zeros(4); mujoco.mju_mat2Quat(q, d0.geom_xmat[g])
                sc['static'].append({'shape': 'box', 'size': R5(2 * m0.geom_size[g]), 'pose': R5(list(d0.geom_xpos[g]) + list(q))})
        acts, flags, hits, touched, se, sp = forces(sc['family'], A['est'][0], A['est'][1], ip['dv'], ip['slope']), set(), 0, False, [], []
        for n, act in enumerate(acts):
            res = {k: simulate(mods[k], ip['pl'], act['vector']) for k in mods}
            for k, (tr, inf) in res.items():
                act[k] = tr
                if inf['nan']: flags.add('%s: non-finite state' % k)
                if inf['v'] > 5: flags.add('%s: speed %.1f m/s' % (k, inf['v']))
                if inf['z'] < -.005: flags.add('%s: center below ground' % k)
                if inf['pen'] < -.003: flags.add('%s: initial penetration %.4f' % (k, inf['pen']))
                if inf['warn']: flags.add('%s: solver warnings' % k)
            r = act['real']; touched |= res['real'][1]['ts']
            if np.linalg.norm(np.subtract(r[-1][7:10], r[0][7:10])) > .005: hits += 1
            e, p = err(r, act['pred']), err(r, act['prior']); se.append(e); sp.append(p); E.append(e); P.append(p)
            fam[sc['family']][0] += 1; fam[sc['family']][1] += e; fam[sc['family']][2] += p
            if e > worst[0]: worst = (e, sc['id'], n)
        if sc['family'] in ('ramp', 'gate') and not touched: flags.add('A never contacted static')
        if hits == 0: flags.add('B never moved (no success level)')
        if hits == 5: flags.add('B moved at all levels (no failure level)')
        sc['meta']['hits'] = hits; sc['flags'] = sorted(flags); sc['actions'] = acts
        fails += ['scene %d: %s' % (sc['id'], x) for x in sc['flags']]
        scenes.append(sc)
        print('[%2d/72] %-6s %-8s->%-8s mae %6.1f mm  prior %6.1f mm  hits %d/5 %s'
              % (sc['id'], sc['family'], A['shape'], B['shape'], np.mean(se), np.mean(sp), hits, '; '.join(sc['flags'])))
    met = {'n': len(E), 'maeMm': round(float(np.mean(E)), 3), 'priorMm': round(float(np.mean(P)), 3),
           'massG': round(float(np.mean(mE)), 3), 'friction': round(float(np.mean(fE)), 4),
           'families': {f: {'n': v[0], 'maeMm': round(v[1] / v[0], 3), 'priorMm': round(v[2] / v[0], 3)} for f, v in fam.items()},
           'trainN': int(fm.get('trainN', fm.get('n', 0))), 'worstMm': round(worst[0], 3), 'worstScene': worst[1],
           'worstAction': worst[2], 'medianMm': round(float(np.median(E)), 3), 'massMaxG': round(float(np.max(mE)), 3),
           'frictionMax': round(float(np.max(fE)), 4), 'nObjects': len(mE), 'flaggedScenes': sum(1 for s in scenes if s['flags'])}
    with open('metrics.json', 'w') as fh:
        json.dump({'metrics': met, 'fit': fm, 'failures': fails, 'limitations': LIMITS}, fh, indent=1,
                  default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    with open('data.js', 'w') as fh:
        fh.write('window.LAB3=' + json.dumps({'metrics': met, 'scenes': scenes}, separators=(',', ':')) + ';\n')
    print('\ntrials %d | learned MAE %.1f mm | prior %.1f mm | worst %.1f mm (scene %d action %d)'
          % (met['n'], met['maeMm'], met['priorMm'], met['worstMm'], worst[1], worst[2]))
    print('mass err %.1f g | friction err %.3f over %d objects' % (met['massG'], met['friction'], len(mE)))
    for f, v in met['families'].items(): print('  %-6s n=%d mae %.1f prior %.1f' % (f, v['n'], v['maeMm'], v['priorMm']))
    print('check failures: %d' % len(fails)); [print('  ' + x) for x in fails]
    print('limitations:'); [print('  - ' + x) for x in LIMITS]


if __name__ == '__main__':
    main()
