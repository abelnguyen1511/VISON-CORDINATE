"""Xếp vật bằng mô phỏng rơi (MuJoCo, giấy phép Apache 2.0): vật tự nằm xuống, tựa vào nhau, chồng lên nhau nên không lơ lửng và không xuyên nhau.

Mỗi vật đích gồm các mảnh lồi ôm sát lưới thật. Đồ lạ trên bàn đứng yên (coi như dính bàn). Trong máy tính vật lý đơn vị là cm, ngoài này là mm.
"""
import os

os.environ.setdefault("MUJOCO_GL", "disable")
import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def _lang_tru(P, z0, z1):
    P = np.asarray(P, float)
    return np.r_[np.c_[P, np.full(len(P), z0)], np.c_[P, np.full(len(P), z1)]]


def manh_loi(dich):
    """Vật thường: một bao lồi (vật khác không chui được vào chỗ lõm của nó). Trả về tên -> [mảnh lồi]: mảng điểm (mm, hệ của khoi.obj) hoặc ('tru', r, x0, x1, cao trục)."""
    from vat_dich import GOC_BA, TEN
    ra = {t: [_bao(dich.V[t])] for t in TEN if t not in GOC_BA}
    if "hop_tai_nghe" in TEN:
        ra["hop_tai_nghe"] = [_bao(dich.V["hop_tai_nghe"])]
    m = [_lang_tru([(-50, -23), (50, -23), (50, 23), (-50, 23)], 0, 3), _lang_tru([(-17.4, 8.7), (17.4, 8.7), (17.4, 11.7), (-17.4, 11.7)], 3, 24)]
    for s in (1, -1):
        d = np.array([s, 1])
        m += [_lang_tru(np.array([(17.4, 8.7), (45.9, 3.7), (46.5, 6.8), (17.4, 11.8)]) * d, 3, 24),
              _lang_tru(np.array([(16.5, 11.7), (17.4, 16.7), (21.8, 15.9), (23.7, 12.2), (23.4, 10.7)]) * d, 3, 22.5),
              _lang_tru(np.array([(16.5, 11.7), (16.8, 13.4), (23.7, 12.2), (23.4, 10.7)]) * d, 22, 24),
              _lang_tru(np.array([(39.6, 7.9), (42.9, 12.2), (47.2, 11.4), (45.9, 3.7)]) * d, 3, 22.5),
              _lang_tru(np.array([(39.6, 7.9), (39.8, 9.4), (46.7, 8.2), (45.9, 3.7)]) * d, 22, 24),
              np.r_[np.c_[np.array([(29.4, -13.5), (26.1, -13.0), (32.5, 6.1), (29.5, 6.6)]) * d, np.full(4, 3.0)], np.c_[np.array([(32.4, 5.6), (29.4, 6.1)]) * d, np.full(2, 23.4)]]]
    a = np.arange(16) * np.pi / 8
    con = np.concatenate([np.c_[np.full(16, 61.5 - s), r * np.cos(a), 5 + r * np.sin(a)] for s, r in ((0, .3), (1.6, 1.0), (4, 2.1), (12.4, 4.6))])
    return ra | {"camera_mount": m, "but": [("tru", 5.0, -61.5, 49.1, 5.0), con]}


def _bao(V):
    v = V[ConvexHull(V).vertices]
    k = np.random.default_rng(0).choice(len(v), min(len(v), 420), replace=False)
    # giữ đủ điểm cực theo nhiều hướng để bao lồi không hụt
    h = np.random.default_rng(1).normal(size=(900, 3)); h /= np.linalg.norm(h, axis=1, keepdims=True)
    k = np.unique(np.r_[k, (v @ h.T).argmax(0), (v @ np.r_[np.eye(3), -np.eye(3)].T).argmax(0)])
    return v[k]


mujoco.set_mju_user_warning(lambda t: None)                     # không ghi MUJOCO_LOG.TXT; mô phỏng hỏng thì San.hong báo
KL = {"camera_mount": 24.0, "but": 9.0, "hop_tai_nghe": 45.0}    # gam


def _q(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


_s = lambda a: " ".join(f"{x:.5g}" for x in np.ravel(a))


class San:
    """vat: [tên vật đích]; do: các khối va chạm đứng yên [(kiểu, cỡ, tâm, R)] với kiểu 'hop' (nửa cạnh), 'tru' (r, nửa dài, trục X), 'nang' (viên nang, như tru), 'loi' (điểm)."""

    def __init__(s, loi, vat, do=(), ma_sat=.45, dich=None):
        s.vat, s.tam, s.hong = list(vat), dich.tam, False
        tai, than, i = [], [], 0
        for j, t in enumerate(s.vat):
            g = []
            for p in loi[t]:
                if isinstance(p, tuple):
                    _, r, x0, x1, cao = p
                    g.append(f'<geom type="cylinder" size="{r / 10:.5g} {(x1 - x0) / 20:.5g}" pos="{(x0 + x1) / 20:.5g} 0 {cao / 10:.5g}" quat="0.70710678 0 0.70710678 0"/>')
                else:
                    tai.append(f'<mesh name="m{i}" vertex="{_s(p / 10)}"/>')
                    g.append(f'<geom type="mesh" mesh="m{i}" pos="0 0 0"/>')
                    i += 1
            # quán tính: lấy hộp bao cho gọn, trọng tâm lấy đúng từ lưới
            c, m = s.tam[t] / 10, KL[t] if t in KL else float(dich.z[t + "_nang"])
            d = {"camera_mount": (10, 4.6, 1.8), "but": (12.3, 1, 1), "hop_tai_nghe": (6.1, 4.8, 2.4)}.get(t)
            d = np.maximum(np.ptp(dich.V[t], 0) / 10, .3) if d is None else d
            I = [m / 12 * (d[1] ** 2 + d[2] ** 2), m / 12 * (d[0] ** 2 + d[2] ** 2), m / 12 * (d[0] ** 2 + d[1] ** 2)]
            than.append(f'<body name="v{j}" pos="0 0 {200 + 40 * j}"><freejoint/><inertial pos="{_s(c)}" mass="{m}" diaginertia="{_s(I)}"/>{"".join(g)}</body>')
        yen = []
        for kieu, co, tam, R in do:
            if kieu == "loi":
                tai.append(f'<mesh name="m{i}" vertex="{_s((np.asarray(co) @ np.asarray(R).T + tam) / 10)}"/>')
                yen.append(f'<geom type="mesh" mesh="m{i}"/>')
                i += 1
                continue
            R = np.asarray(R, float)
            if kieu in ("tru", "nang"):
                R = R @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.]])
            yen.append(f'<geom type="{dict(hop="box", tru="cylinder", nang="capsule")[kieu]}" size="{_s(np.asarray(co, float) / 10)}" pos="{_s(np.asarray(tam, float) / 10)}" quat="{_s(_q(R))}"/>')
        s.m = mujoco.MjModel.from_xml_string(f'''<mujoco><compiler angle="radian" inertiafromgeom="false" balanceinertia="true"/>
<option timestep="0.002" gravity="0 0 -981" cone="elliptic" impratio="4" iterations="40"/><size memory="24M"/>
<default><geom condim="6" friction="{ma_sat} 0.02 0.012" solref="0.005 1" solimp="0.97 0.995 0.002" margin="0" density="1"/></default>
<asset>{"".join(tai)}</asset><worldbody><geom type="plane" size="0 0 1"/>{"".join(yen)}{"".join(than)}</worldbody></mujoco>''')
        s.d = mujoco.MjData(s.m)
        s.b = [mujoco.mj_name2id(s.m, mujoco.mjtObj.mjOBJ_BODY, f"v{j}") for j in range(len(s.vat))]
        s.cat = set(range(len(s.vat)))                          # vật đang cất trên cao, chưa đem ra
        s.m.body_gravcomp[s.b] = 1

    def dat(s, j, R, t):
        """Đặt vật j: X_bàn = R X + t (mm)."""
        a = s.m.jnt_qposadr[s.m.body_jntadr[s.b[j]]]
        s.d.qpos[a:a + 3], s.d.qpos[a + 3:a + 7] = np.asarray(t, float) / 10, _q(R)
        v = s.m.jnt_dofadr[s.m.body_jntadr[s.b[j]]]
        s.d.qvel[v:v + 6] = 0
        s.cat.discard(j)
        s.m.body_gravcomp[s.b[j]] = 0

    def cat_di(s, j):
        s.dat(j, np.eye(3), (0, 0, 2000 + 400 * j))
        s.cat.add(j)
        s.m.body_gravcomp[s.b[j]] = 1

    def the(s, j):
        return s.d.xmat[s.b[j]].reshape(3, 3).copy(), s.d.xpos[s.b[j]] * 10

    def cham(s, j):
        """Lún sâu nhất của vật j vào thứ khác (mm, 0 nếu không chạm) và các vật đích nó chạm."""
        mujoco.mj_kinematics(s.m, s.d); mujoco.mj_comPos(s.m, s.d); mujoco.mj_collision(s.m, s.d)
        sau, voi = 0.0, set()
        for c in s.d.contact[:s.d.ncon]:
            a, b = s.m.geom_bodyid[c.geom1], s.m.geom_bodyid[c.geom2]
            if s.b[j] in (a, b):
                sau = max(sau, -c.dist * 10)
                o = b if a == s.b[j] else a
                if o in s.b:
                    voi.add(s.b.index(o))
        return sau, voi

    def lang(s, giay=1.2):
        """Chạy tới khi mọi vật nằm yên. Trả về True nếu yên thật."""
        yen = 0
        for _ in range(int(giay / .002 / 10)):
            mujoco.mj_step(s.m, s.d, 10)
            v = s.d.qvel.reshape(-1, 6)[[j for j in range(len(s.vat)) if j not in s.cat]]
            yen = yen + 1 if not len(v) or (np.abs(v[:, :3]).max() < .15 and np.abs(v[:, 3:]).max() < .06) else 0
            if yen >= 4:
                break
            if not np.isfinite(s.d.qpos).all() or any(w.number for w in s.d.warning):
                s.hong = True
                return False
        mujoco.mj_kinematics(s.m, s.d)
        return yen >= 4
