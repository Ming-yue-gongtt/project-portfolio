# -*- coding: utf-8 -*-
"""曲率应用 02：桥梁摩擦摆支座，初位移释放模型，非地震设计仿真。"""
import math as m
import sys
import time
import tkinter as tk
from tkinter import ttk

G, R1, X0 = 9.81, 1.5, .18
SECONDS = 10
BLUE, ORANGE = "#2563eb", "#b45309"


def period(r):
    return 2*m.pi*m.sqrt(r/G)


def displacement(t, r, mu, x0=X0):
    """解 x'' + g*x/R = -mu*g*sign(x')，假设初速度为零。
    每半个周期到达转折点；若静摩擦能抵住重力恢复力，就停在当地。
    静、动摩擦系数取同一个值；忽略竖向惯性和地面输入。
    """
    w = m.sqrt(G/r)
    if mu == 0:
        return x0*m.cos(w*t)
    half = m.pi/w
    a = x0
    threshold = mu*r
    for _ in range(int(t/half)):
        if abs(a) <= threshold:
            return a
        a = 2*m.copysign(threshold, a)-a
    if abs(a) <= threshold:
        return a
    eq = m.copysign(threshold, a)
    return eq+(a-eq)*m.cos(w*(t % half))


def height(x, r):
    """圆弧几何高度，用等价写法避免作差消去。"""
    return x*x/(r+m.sqrt(r*r-x*x))


def self_test():
    for r in [1, 1.5, 4, 6]:
        t = period(r)
        assert m.isclose(displacement(t, r, 0), X0)
        assert m.isclose(displacement(t/4, r, 0), 0, abs_tol=1e-12)
        assert m.isclose(displacement(t/2, r, 0), -X0)
        assert displacement(10, r, X0/r+.001) == X0
        for mu in [.001, .012, .06]:
            assert abs(displacement(t/2, r, mu)) <= X0+1e-12
            assert abs(displacement(400, r, mu)) <= mu*r+1e-12
    assert period(4) > period(1.5) and height(.18, 4) < height(.18, 1.5)
    print("Bridge: periods, geometry and stick/slip cases PASS")


class Demo:
    def __init__(self, root):
        self.root = root
        root.title("曲率应用 02 · 桥梁摩擦摆支座")
        root.geometry("960x730")
        root.minsize(760, 620)
        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="02  桥梁摩擦摆支座：曲面越平，回摆越慢",
                  font=("Microsoft YaHei", 16, "bold")).pack(anchor="w")
        ttk.Label(main, text="简化实验：把两座桥面都拉偏 0.18 m，同时松手，比较自由回摆。",
                  padding=(0, 5, 0, 8)).pack(anchor="w")
        self.r, self.mu = tk.DoubleVar(value=4), tk.DoubleVar(value=.012)
        controls = ttk.Frame(main)
        controls.pack(fill="x")
        for label, var, lo, hi in [("支座 B 半径 R (m)", self.r, 1, 6),
                                   ("两支座摩擦系数 μ", self.mu, 0, .06)]:
            col = ttk.Frame(controls)
            col.pack(side="left", fill="x", expand=True, padx=(0, 12))
            ttk.Label(col, text=label).pack(anchor="w")
            ttk.Scale(col, variable=var, from_=lo, to=hi,
                      command=lambda _: self.reset()).pack(fill="x")
        actions = ttk.Frame(main, padding=(0, 7))
        actions.pack(fill="x")
        self.toggle_btn = ttk.Button(actions, text="暂停", command=self.toggle)
        self.toggle_btn.pack(side="left", padx=(0, 5))
        ttk.Button(actions, text="从偏移处释放", command=self.release).pack(side="left", padx=5)
        ttk.Button(actions, text="无摩擦对比", command=lambda: self.set_mu(0)).pack(side="left", padx=5)
        ttk.Button(actions, text="恢复摩擦", command=lambda: self.set_mu(.012)).pack(side="left", padx=5)
        self.readout = ttk.Label(main, padding=(0, 2, 0, 8), font=("Microsoft YaHei", 10))
        self.readout.pack(anchor="w")
        self.c = tk.Canvas(main, background="#f5f8fc", highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        ttk.Label(main, text="先点「无摩擦对比」看快慢，再加摩擦看振幅衰减。"
                  "摩擦够大时，可能在偏心处停住。", padding=(0, 8, 0, 0)).pack(anchor="w")
        self.t, self.last, self.playing = 0., time.perf_counter(), True
        self.cache = None
        self.tick()

    def reset(self):
        self.t, self.last = 0., time.perf_counter()

    def release(self):
        self.reset()
        self.playing = True
        self.toggle_btn.config(text="暂停")

    def set_mu(self, value):
        self.mu.set(value)
        self.release()

    def toggle(self):
        self.playing = not self.playing
        self.toggle_btn.config(text="暂停" if self.playing else "继续")

    def tick(self):
        now = time.perf_counter()
        if self.playing:
            self.t = min(SECONDS, self.t + min(now-self.last, .10))
            if self.t >= SECONDS:
                self.playing = False
                self.toggle_btn.config(text="继续")
        self.last = now
        self.draw(round(self.r.get(), 2), round(self.mu.get(), 3))
        self.root.after(32, self.tick)

    def draw(self, r2, mu):
        self.readout.config(text=f"A：R = {R1:.2f} m，κ = {1/R1:.2f} m⁻¹，T₀ = {period(R1):.2f} s"
                                 f"       B：R = {r2:.2f} m，κ = {1/r2:.2f} m⁻¹，T₀ = {period(r2):.2f} s"
                                 f"       μ = {mu:.3f}")
        c = self.c
        w, h = c.winfo_width(), c.winfo_height()
        if w < 100 or h < 100:
            return
        c.delete("all")
        upper = int(h*.52)
        base = upper-20
        for j, (r, color) in enumerate([(R1, BLUE), (r2, ORANGE)]):
            cx = w*(.25 + .5*j)
            sx = w*.31/.62
            sy = min(2100, max(600, (upper-85)*13))
            span = .30

            def p(x):
                return cx+sx*x, base-sy*height(x, r)

            c.create_text(cx, 15, text=f"支座 {'AB'[j]}  |  R = {r:.2f} m",
                          fill=color, anchor="n", font=("Microsoft YaHei", 11, "bold"))
            c.create_line(cx, 49, cx, base+10, fill="#9caec1", dash=(4, 4))
            arc = [q for i in range(81) for q in p(-span+2*span*i/80)]
            c.create_line(*arc, fill="#475569", width=6)
            c.create_line(cx-sx*span-7, base+11, cx+sx*span+7, base+11, fill="#94a3b8", width=4)
            x = displacement(self.t, r, mu)
            px, py = p(x)
            c.create_oval(px-8, py-15, px+8, py, fill=color, outline="")
            c.create_rectangle(px-4, py-30, px+4, py-10, fill=color, outline="")
            c.create_rectangle(px-44, py-42, px+44, py-27, fill=color, outline="")
            c.create_text(px, py-35, text="桥面", fill="white", font=("Microsoft YaHei", 9))
            c.create_text(cx, 41, text=f"x = {x*100:+.1f} cm", fill=color, anchor="n")

        c.create_text(14, upper+6, text="桥面相对地面的水平位移 x（cm）｜上图竖向夸张",
                      fill="#34445a", anchor="nw")
        xl, xr, yt, yb = 56, w-22, upper+40, h-31
        yc = (yt+yb)/2
        scale_y = (yb-yt)/.42

        def xy(t, x):
            return xl+(xr-xl)*t/SECONDS, yc-x*scale_y

        for x in [-.18, -.09, 0, .09, .18]:
            _, y = xy(0, x)
            c.create_line(xl, y, xr, y, fill="#9aafc3" if x == 0 else "#dde6f0")
            c.create_text(xl-8, y, text=f"{x*100:.0f}", anchor="e", fill="#475569")
        for t in range(0, SECONDS+1, 2):
            xx, _ = xy(t, 0)
            c.create_line(xx, yt, xx, yb, fill="#dde6f0")
            c.create_text(xx, yb+4, text=f"{t} s", anchor="n", fill="#475569")
        if self.cache is None or self.cache[0] != (r2, mu):
            curves = [[(i*SECONDS/500, displacement(i*SECONDS/500, r, mu))
                       for i in range(501)] for r in [R1, r2]]
            self.cache = ((r2, mu), curves)
        xt, _ = xy(self.t, 0)
        c.create_line(xt, yt, xt, yb, fill="#6a7c91", dash=(3, 4))
        for j, (r, color) in enumerate([(R1, BLUE), (r2, ORANGE)]):
            data = [q for t, x in self.cache[1][j] for q in xy(t, x)]
            c.create_line(*data, fill=color, width=2, dash=(5, 3) if j else None)
            xx, yy = xy(self.t, displacement(self.t, r, mu))
            c.create_oval(xx-4, yy-4, xx+4, yy+4, fill=color, outline="white")
        c.create_text(w-22, upper+6, text=f"t = {self.t:.2f} s   |   T₀ = 2π√(R/g)",
                      anchor="ne", fill="#34445a")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        root = tk.Tk()
        app = Demo(root)
        if "--smoke-test" in sys.argv:
            checked = []
            def check():
                try:
                    for r in [1, 1.5, 4, 6]:
                        for mu in [0, .012, .06]:
                            app.t = 2.3
                            app.draw(r, mu)
                            assert len(app.c.find_all()) > 25
                    app.set_mu(0)
                    assert app.t == 0 and app.mu.get() == 0
                    checked.append(True)
                finally:
                    root.destroy()
            root.after(250, check)
        root.mainloop()
        if "--smoke-test" in sys.argv:
            assert checked
            print("Bridge Tk window and drawing PASS")
