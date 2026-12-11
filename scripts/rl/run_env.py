"""段階 7.2：走る（両足が床から離れる時がある）強化学習の環境（T1）。

- 体・関節の強さ・強くする工夫（床の摩擦・体の重さ・関節の摩擦を変える、ときどき胴を押す）は、段階 6.1〜6.7 と同じ（kick_cycle_env）
- 方策が動かす関節：腕 8 ＋ 腰 1 ＋ 脚 12 ＝ 21（腕を振ることも覚えられる）。出力は立つ姿勢からのずれ
- 方策に渡すもの：胴の向き（重力の向き）・回る速さ・関節の角度と速さ・前の出力・指令の速さ（前・横・回る）・足の時間割の位相。
  体の本当の速さは渡さない（Booster の歩く方策と同じ）
- 足の時間割：左右交互。床に着いている割合は、速さの指令が大きいほど小さくする（止まっている時 60 %、1.25 m/s 以上で 35 %）。
  50 % より小さい時は、1 歩ごとに両足が床から離れる時間がある（走る）
- 報酬：指令の速さに合わせる・足の時間割に合わせる・時間割で空中の間に本当に両足が離れている・振る足の高さ・胴をまっすぐ・
  胴の高さ・動きのなめらかさ・関節の範囲・足が滑らない・足を交差させない
- 段階（level）で、前へ進む速さの指令の上限を上げる（1：1.0 m/s、2：1.6 m/s、3：2.2 m/s）
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

import kick_cycle_env as ke

N_ACT = ke.N_ACT
SOLE = ke.SOLE
LEVELS = {1: 1.0, 2: 1.6, 3: 2.2}                 # 前へ進む速さの指令の上限（m/s）
DUTY_STAND, DUTY_RUN, V_RUN = 0.6, 0.35, 1.25       # 床に着いている割合：止まっている時、走る時（V_RUN m/s 以上）
FEET_GAP = 0.12                                     # 足の横の間の下限（足の幅は 10 cm）
# 足の裏の箱の 8 つの角（足の部品の座標）。床から離れたかは、一番低い角の高さで見る（原点の高さで見ると、足を傾けて
# つま先やかかとだけが床に着いている時も「離れた」と数えてしまった）
_HX, _HY = 0.112, 0.05
FOOT_CORNERS = np.array([[0.01 + sx * _HX, sy * _HY, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (0.0, -0.03)])


def duty_of(vx):
    return jp.clip(DUTY_STAND - (DUTY_STAND - DUTY_RUN) * jp.abs(vx) / V_RUN, DUTY_RUN, DUTY_STAND)


def default_config(level=1) -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        episode_length=1000,                    # 20 秒
        action_repeat=1,
        action_scale=0.5,
        impl="warp",
        naconmax=8 * 8192,
        njmax=64,
        level=level,
        vx_max=LEVELS[level],
        vx_min=-0.3,
        vy=[-0.3, 0.3], wz=[-0.5, 0.5],
        cmd_interval=[4.0, 6.0],                # 指令を変える間隔（秒）
        stand_prob=0.1,                         # 止まる指令の割合
        freq=[1.6, 2.0],                        # 足の時間割の周波数（Hz、1 秒の往復の回数）
        swing_h=0.10,                           # 振る足の高さ
        push_interval=[3.0, 6.0], push_force=[10.0, 50.0],
        noise_config=config_dict.create(level=1.0, scales=config_dict.create(
            joint_pos=0.02, joint_vel=1.0, gravity=0.05, gyro=0.2)),
        reward_config=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=2.0,           # 前・横の速さが指令に合う
                tracking_ang_vel=1.5,           # 回る速さが指令に合う（0.5・目盛り 0.25 では甘く、指令 0 でも 4 秒で 27° 回った）
                # 速さは約 avg_t 秒でならした値で比べる（走ると 1 歩ごとに胴が左右へ揺れ・回るので、その瞬間の値では
                # 揺れだけで点が下がり、平均の片寄り（少しずつ回っていく）を直す手がかりにならなかった）
                contact=1.0,                    # 足が床に着いているかが時間割に合う
                flight=3.0,                     # 時間割で空中の間に、本当に両足が離れている（1.0 では本番の場面で離れなかった）
                swing_height=0.5,               # 振る足の高さが目標に合う
                orientation=-2.0,               # 胴が傾く
                base_height=-10.0,              # 胴の高さが目標から外れる
                lin_vel_z=-0.1,
                ang_vel_xy=-0.05,
                action_rate=-0.01,
                torques=-1e-5,
                dof_pos_limits=-1.0,
                feet_slip=-0.25,
                feet_distance=-10.0,            # 足が近すぎる（交差しそう）
                arm_pose=-0.05,                 # 腕・腰が立つ姿勢から大きく外れる
                termination=-50.0,
                alive=0.5,
            ),
            sigma_vel=0.05, sigma_ang=0.02, avg_t=0.5, sigma_h=0.0025, base_h=0.66,
        ),
    )


class Run(mjx_env.MjxEnv):
    def __init__(self, config: config_dict.ConfigDict = default_config(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config, config_overrides)
        m = ke.build_model(None)
        m.opt.timestep = self.sim_dt
        self._mj_model = m
        self._mjx_model = mjx.put_model(m, impl=self._config.impl)
        self._xml_path = ke.T1_XML.as_posix()
        q0 = ke.home_qpos()
        self._q0 = jp.array(q0)
        self._ctrl0 = jp.array(q0[7:7 + m.nu])
        self._act_idx = jp.arange(2, 2 + N_ACT)
        self._trunk = m.body("Trunk").id
        self._feet = np.array([m.body("left_foot_link").id, m.body("right_foot_link").id])
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(2, 2 + N_ACT)]
        self._arm_mask = jp.array([not any(k in n for k in ("Hip", "Knee", "Ankle")) for n in names], dtype=jp.float32)
        jid = [m.actuator_trnid[a, 0] for a in range(2, 2 + N_ACT)]
        rng = np.array([m.jnt_range[j] for j in jid])
        mid, half = rng.mean(axis=1), (rng[:, 1] - rng[:, 0]) / 2
        self._q_lo, self._q_hi = jp.array(mid - 0.95 * half), jp.array(mid + 0.95 * half)

    @property
    def action_size(self) -> int:
        return N_ACT

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    # ---------------------------------------------------------------- 指令と時間割
    def _sample_command(self, rng):
        c = self._config
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        cmd = jp.array([jax.random.uniform(k1, minval=c.vx_min, maxval=c.vx_max),
                        jax.random.uniform(k2, minval=c.vy[0], maxval=c.vy[1]),
                        jax.random.uniform(k3, minval=c.wz[0], maxval=c.wz[1])])
        return jp.where(jax.random.bernoulli(k4, c.stand_prob), jp.zeros(3), cmd)

    def _desired(self, info):
        """足ごとの位相（0〜1）と、床に着いているはずか、振る間の進み具合。"""
        ph = jp.mod(info["phase"] + jp.array([0.0, 0.5]), 1.0)
        d = duty_of(info["command"][0])
        stance = ph < d
        s = jp.clip((ph - d) / (1 - d), 0.0, 1.0)
        return ph, d, stance, s

    def reset(self, rng: jax.Array) -> mjx_env.State:
        c = self._config
        rng, k1, k2, k3, k4, k5 = jax.random.split(rng, 6)
        q = self._q0.at[7:].add(jax.random.uniform(k1, (self._q0.shape[0] - 7,), minval=-0.03, maxval=0.03))
        data = mjx_env.make_data(self.mj_model, qpos=q, qvel=jp.zeros(self.mjx_model.nv), ctrl=self._ctrl0,
                                 impl=self.mjx_model.impl.value, naconmax=c.naconmax, njmax=c.njmax)
        data = mjx.forward(self.mjx_model, data)
        info = {"rng": rng, "step": 0, "last_act": jp.zeros(N_ACT),
                "command": self._sample_command(k2),
                "cmd_next": jp.round(jax.random.uniform(k3, minval=c.cmd_interval[0], maxval=c.cmd_interval[1]) / self.dt).astype(jp.int32),
                "freq": jax.random.uniform(k4, minval=c.freq[0], maxval=c.freq[1]),
                "phase": jp.zeros(()),
                "feet_prev": data.xpos[self._feet],
                "v_avg": jp.zeros(3),
                "push_next": jp.round(jax.random.uniform(k5, minval=c.push_interval[0], maxval=c.push_interval[1]) / self.dt).astype(jp.int32),
                "push_vec": jp.zeros(3), "push_left": 0}
        info["first"] = {k: info[k] for k in ("command", "cmd_next", "freq", "feet_prev", "push_next")}
        metrics = {f"reward/{k}": jp.zeros(()) for k in c.reward_config.scales.keys()}
        metrics.update(vel_err=jp.zeros(()), yaw_err=jp.zeros(()), flight=jp.zeros(()), contact_ok=jp.zeros(()))
        obs = self._get_obs(data, info)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info, c = state.info, self._config
        ctrl = self._ctrl0.at[self._act_idx].add(action * c.action_scale)
        info["rng"], k1, k2, k3, k4, k5 = jax.random.split(info["rng"], 6)
        start_push = info["step"] >= info["push_next"]
        ang = jax.random.uniform(k1, minval=-jp.pi, maxval=jp.pi)
        mag = jax.random.uniform(k2, minval=c.push_force[0], maxval=c.push_force[1])
        info["push_vec"] = jp.where(start_push, jp.array([jp.cos(ang), jp.sin(ang), 0.0]) * mag, info["push_vec"])
        info["push_left"] = jp.where(start_push, 5, info["push_left"])
        info["push_next"] = jp.where(start_push, info["step"] + jp.round(
            jax.random.uniform(k3, minval=c.push_interval[0], maxval=c.push_interval[1]) / self.dt).astype(jp.int32), info["push_next"])
        xfrc = jp.zeros((self.mjx_model.nbody, 6)).at[self._trunk, :3].set(jp.where(info["push_left"] > 0, info["push_vec"], 0.0))
        data = state.data.replace(xfrc_applied=xfrc)
        info["push_left"] = jp.maximum(info["push_left"] - 1, 0)
        data = mjx_env.step(self.mjx_model, data, ctrl, self.n_substeps)
        info["step"] = info["step"] + 1
        info["phase"] = jp.mod(info["phase"] + info["freq"] * self.dt, 1.0)
        # 指令をときどき変える
        new_cmd = info["step"] >= info["cmd_next"]
        info["command"] = jp.where(new_cmd, self._sample_command(k4), info["command"])
        info["cmd_next"] = jp.where(new_cmd, info["step"] + jp.round(
            jax.random.uniform(k5, minval=c.cmd_interval[0], maxval=c.cmd_interval[1]) / self.dt).astype(jp.int32), info["cmd_next"])

        obs = self._get_obs(data, info)
        done = self._get_termination(data)
        rewards, extra = self._get_reward(data, action, info, done)
        rewards = {k: v * c.reward_config.scales[k] for k, v in rewards.items()}
        reward = jp.clip(sum(rewards.values()) * self.dt, -10.0, 10.0)
        info["last_act"] = action
        info["feet_prev"] = data.xpos[self._feet]
        info["v_avg"] = extra.pop("v_avg_new")
        # やり直す時（倒れた時・20 秒たった時）：体は最初の状態に戻るので、ほかも最初に戻す
        restart = done | (info["step"] >= c.episode_length)
        info["step"] = jp.where(restart, 0, info["step"])
        info["last_act"] = jp.where(restart, jp.zeros(N_ACT), info["last_act"])
        info["phase"] = jp.where(restart, 0.0, info["phase"])
        info["v_avg"] = jp.where(restart, jp.zeros(3), info["v_avg"])
        info["push_left"] = jp.where(restart, 0, info["push_left"])
        for k in ("command", "cmd_next", "freq", "feet_prev", "push_next"):
            info[k] = jp.where(restart, info["first"][k], info[k])
        for k, v in rewards.items():
            state.metrics[f"reward/{k}"] = v
        state.metrics.update(**extra)
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype), info=info)

    def _foot_low(self, data):
        """それぞれの足の、足の裏の箱の一番低い角の高さ。"""
        R = data.xmat[self._feet].reshape(2, 3, 3)
        z = data.xpos[self._feet, 2][:, None] + jp.einsum("fij,cj->fci", R, jp.array(FOOT_CORNERS))[:, :, 2]
        return jp.min(z, axis=1)

    def _get_termination(self, data):
        up = data.xmat[self._trunk].reshape(3, 3)[2, 2]
        return (up < 0.5) | (data.xpos[self._trunk, 2] < 0.40) | jp.isnan(data.qpos).any()

    def _get_obs(self, data, info):
        info["rng"], *keys = jax.random.split(info["rng"], 5)
        nz = self._config.noise_config

        def noisy(x, scale, key):
            return x + (2 * jax.random.uniform(key, shape=x.shape) - 1) * nz.level * scale

        R = data.xmat[self._trunk].reshape(3, 3)
        gravity = R.T @ jp.array([0.0, 0.0, -1.0])
        q = data.qpos[7:][self._act_idx]
        dq = data.qvel[6:][self._act_idx]
        ph, d, stance, s = self._desired(info)
        state = jp.hstack([
            noisy(gravity, nz.scales.gravity, keys[0]),
            noisy(data.qvel[3:6], nz.scales.gyro, keys[1]),
            noisy(q, nz.scales.joint_pos, keys[2]) - self._ctrl0[self._act_idx],
            noisy(dq, nz.scales.joint_vel, keys[3]) * 0.1,
            info["last_act"],
            info["command"],
            jp.cos(2 * jp.pi * info["phase"]), jp.sin(2 * jp.pi * info["phase"]),
            d, info["freq"],
        ])
        heights = self._foot_low(data)
        privileged = jp.hstack([state, data.qvel[:3], data.xpos[self._trunk, 2:3], heights, data.actuator_force])
        return {"state": state, "privileged_state": privileged}

    def _get_reward(self, data, action, info, done):
        c = self._config.reward_config
        R = data.xmat[self._trunk].reshape(3, 3)
        g = R.T @ jp.array([0.0, 0.0, -1.0])
        yaw = jp.arctan2(R[1, 0], R[0, 0])
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        v = data.qvel[0:3]
        v_loc = jp.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]])          # 胴の向きの座標の前・横の速さ
        cmd = info["command"]
        a_ = self.dt / c.avg_t
        v_avg = (1 - a_) * info["v_avg"] + a_ * jp.array([v_loc[0], v_loc[1], data.qvel[5]])   # ならした前・横・回る速さ
        vel_err = jp.sum(jp.square(v_avg[:2] - cmd[:2]))
        yaw_err = jp.square(v_avg[2] - cmd[2])
        ph, d, stance, s = self._desired(info)
        heights = self._foot_low(data)
        on = heights < 0.005
        contact_ok = jp.mean((on == stance).astype(jp.float32))
        flight_plan = ~stance[0] & ~stance[1]
        flight = flight_plan & ~on[0] & ~on[1]
        h_tgt = self._config.swing_h * jp.sin(jp.pi * s)
        swing_err = jp.sum(jp.where(~stance, jp.square(heights - h_tgt), 0.0))
        fv = (data.xpos[self._feet] - info["feet_prev"]) / self.dt
        slip = jp.sum(jp.where(on, jp.sum(jp.square(fv[:, :2]), axis=1), 0.0))
        rel = data.xpos[self._feet[0], :2] - data.xpos[self._feet[1], :2]
        lat = -sy * rel[0] + cy * rel[1]                                            # 左足が右足より左にある量
        q = data.qpos[7:][self._act_idx]
        rewards = {
            "tracking_lin_vel": jp.exp(-vel_err / c.sigma_vel),
            "tracking_ang_vel": jp.exp(-yaw_err / c.sigma_ang),
            "contact": contact_ok,
            "flight": flight.astype(jp.float32),
            "swing_height": jp.exp(-swing_err / 0.002) * jp.any(~stance).astype(jp.float32),
            "orientation": jp.sum(jp.square(g[:2])),
            "base_height": jp.square(data.xpos[self._trunk, 2] - c.base_h),
            "lin_vel_z": jp.square(v[2]),
            "ang_vel_xy": jp.sum(jp.square(data.qvel[3:5])),
            "action_rate": jp.sum(jp.square(action - info["last_act"])),
            "torques": jp.sum(jp.square(data.actuator_force)),
            "dof_pos_limits": jp.sum(jp.maximum(self._q_lo - q, 0.0) + jp.maximum(q - self._q_hi, 0.0)),
            "feet_slip": jp.minimum(slip, 10.0),
            "feet_distance": jp.maximum(FEET_GAP - lat, 0.0),
            "arm_pose": jp.sum(self._arm_mask * jp.square(q - self._ctrl0[self._act_idx])),
            "termination": done.astype(jp.float32),
            "alive": jp.array(1.0),
        }
        extra = dict(vel_err=jp.sqrt(vel_err), yaw_err=jp.sqrt(yaw_err), flight=flight.astype(jp.float32), contact_ok=contact_ok, v_avg_new=v_avg)
        return rewards, extra
