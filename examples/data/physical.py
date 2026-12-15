from math import cos, degrees, radians, sin
from random import Random


class CartPole:
    """状态按小车位置、速度、摆杆倾角、角速度排列。倾角向右为正。"""
    cart_mass = 1.0
    pole_mass = 0.1
    half_length = 0.5
    gravity = 9.8
    force = 10.0
    dt = 0.02
    x_limit = 2.4
    theta_limit = radians(12)
    max_steps = 500

    def __init__(self, seed: int | None = None) -> None:
        self.random = Random(seed)
        self.state = None
        self.steps = 0
        self.done = True

    def reset(self) -> tuple[float, ...]:
        self.state = tuple(self.random.uniform(-0.05, 0.05) for _ in range(4))
        self.steps = 0
        self.done = False
        return self.state

    def step(self, action: int) -> tuple[tuple[float, ...], float, bool, bool]:
        """0 向左推，1 向右推。返回新状态、奖励、自然终止和时间截断。"""
        if self.done: raise RuntimeError("请先调用 reset() 开始新的一局")
        if type(action) is not int or action not in (0, 1): raise ValueError("动作必须是整数 0 或 1")
        x, v, theta, omega = self.state
        force = self.force if action else -self.force
        mass = self.cart_mass + self.pole_mass
        length = self.half_length
        s, c = sin(theta), cos(theta)
        a = (force + self.pole_mass * length * omega ** 2 * s) / mass
        alpha = (self.gravity * s - c * a) / (length * (4 / 3 - self.pole_mass * c ** 2 / mass))
        acceleration = a - self.pole_mass * length * alpha * c / mass

        # 显式 Euler 法用同一时刻的速度与加速度更新四个分量。
        x, theta = x + self.dt * v, theta + self.dt * omega
        self.state = (x, v + self.dt * acceleration, theta, omega + self.dt * alpha)
        self.steps += 1
        terminated = abs(x) > self.x_limit or abs(theta) > self.theta_limit
        truncated = self.steps >= self.max_steps
        self.done = terminated or truncated
        return self.state, 1.0, terminated, truncated


class CartPoleReplay:
    """把一局的连续状态按模拟时间回放。绘图不参与环境更新。"""
    def __init__(self, states) -> None:
        self.states = states

    def _repr_svg_(self) -> str:
        duration = (len(self.states) - 1) * CartPole.dt
        motion = ";".join(f"{x * 110:.3f}" for x, _, _, _ in self.states)
        angles = ";".join(f"{degrees(theta):.3f}" for _, _, theta, _ in self.states)
        x, _, theta, _ = self.states[0]
        return f"""<svg xmlns="http://www.w3.org/2000/svg" width="720" height="230" viewBox="0 38 720 230"
            role="img" aria-label="倒立摆运动回放" style="font-family:system-ui,sans-serif;background:white">
          <rect width="720" height="268" fill="white"/>
          <g fill="#334155" text-anchor="middle" font-size="12">
            <path d="M56 201H664 M96 195V208 M360 195V208 M624 195V208" stroke="#64748b"/>
            <text x="96" y="224">−2.4 m</text><text x="360" y="224">0 m</text><text x="624" y="224">2.4 m</text>
            <text x="57" y="252">0 s</text><text x="663" y="252">{duration:g} s</text>
          </g>
          <g transform="translate(360 170)">
            <g transform="translate({x * 110:.3f})">
              <animateTransform attributeName="transform" type="translate" values="{motion}" dur="{duration:g}s" repeatCount="indefinite"/>
              <g fill="#334155"><circle cx="-19" cy="23" r="8"/><circle cx="19" cy="23" r="8"/></g>
              <rect x="-31" y="-5" width="62" height="24" rx="5" fill="#2563eb"/>
              <path d="M0 0V-110" stroke="#94a3b8" stroke-dasharray="4 4"/>
              <g transform="rotate({degrees(theta):.3f})">
                <animateTransform attributeName="transform" type="rotate" values="{angles}" dur="{duration:g}s" repeatCount="indefinite"/>
                <path d="M0 0V-110" stroke="#dc6b19" stroke-width="7" stroke-linecap="round"/>
                <circle cy="-110" r="6" fill="#dc6b19"/>
              </g>
              <circle r="5" fill="white" stroke="#334155" stroke-width="2"/>
            </g>
          </g>
          <path d="M96 248H624" stroke="#e2e8f0" stroke-width="4"/>
          <circle cx="96" cy="248" r="5" fill="#2563eb">
            <animate attributeName="cx" from="96" to="624" dur="{duration:g}s" repeatCount="indefinite"/>
          </circle>
        </svg>"""
