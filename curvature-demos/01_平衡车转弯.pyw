# -*- coding: utf-8 -*-
"""曲率应用 01：双轮平衡车转弯（仅俯视运动学，不模拟防倒控制）。"""
import math as m
import sys
import time
import tkinter as tk
from tkinter import ttk

D = 0.20  # 左右轮中心距，m
BLUE, ORANGE = "#2563eb", "#b45309"


def wheel_speeds(k, v):
    """正曲率左转；假设轮子纯滚动，v 是轮轴中点速度。"""
    return v * (1 - D*k/2), v * (1 + D*k/2)


def pose(k, s):
    """从 (0, 0) 向 +x 出发，行进弧长 s 后的 x, y, 航向。"""
    a = k*s
    if not k:
        return s, 0., 0.
    return m.sin(a)/k, 2*m.sin(a/2)**2/k, a


def self_test():
    for k in [-2, -1, 0, 1, 2]:
        left, right = wheel_speeds(k, .5)
        assert m.isclose((right-left)/D, .5*k, abs_tol=1e-10)
        assert m.isclose((right+left)/2, .5)
    assert pose(0, 2) == (2, 0, 0)
    for k in [-1, 1]:
        x, y, _ = pose(k, m.pi/2)
        assert m.isclose(x, 1) and m.isclose(y, k)
    print("Car: straight, left and right cases PASS")


class Demo:
    def __init__(self, root):
        self.root = root
        root.title("曲率应用 01 · 双轮平衡车")
        root.geometry("960x685")
        root.minsize(720, 580)
        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="01  双轮平衡车：弯有多急，两边轮速就差多少",
                  font=("Microsoft YaHei", 16, "bold")).pack(anchor="w")
        ttk.Label(main, text="俯视差速运动学｜不模拟车身俯仰或防倒控制",
                  padding=(0, 5, 0, 8)).pack(anchor="w")
        self.k = tk.DoubleVar(value=1)
        self.v = tk.DoubleVar(value=.5)
        controls = ttk.Frame(main)
        controls.pack(fill="x")
        for name, var, lo, hi in [("有符号曲率 κ (1/m)", self.k, -2, 2),
                                  ("车速 v (m/s)", self.v, .1, 1)]:
            col = ttk.Frame(controls)
            col.pack(side="left", fill="x", expand=True, padx=(0, 12))
            ttk.Label(col, text=name).pack(anchor="w")
            ttk.Scale(col, variable=var, from_=lo, to=hi,
                      command=lambda _: self.reset()).pack(fill="x")
        actions = ttk.Frame(main, padding=(0, 7))
        actions.pack(fill="x")
        for title, k in [("左转", 1), ("直行", 0), ("右转", -1)]:
            ttk.Button(actions, text=title, command=lambda k=k: self.preset(k)).pack(side="left", padx=(0, 5))
        self.toggle_btn = ttk.Button(actions, text="暂停", command=self.toggle)
        self.toggle_btn.pack(side="left", padx=5)
        ttk.Button(actions, text="重播", command=self.reset).pack(side="left")
        self.readout = ttk.Label(main, padding=(0, 2, 0, 8), font=("Microsoft YaHei", 10))
        self.readout.pack(anchor="w")
        self.c = tk.Canvas(main, background="#f5f8fc", highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        ttk.Label(main, text="试一试：车速保持 0.50 m/s，把 κ 从 +1 调到 +2。"
                  "半径减半，右轮比左轮快的量翻倍。", padding=(0, 8, 0, 0)).pack(anchor="w")
        self.s, self.last, self.playing = 0., time.perf_counter(), True
        self.tick()

    def preset(self, k):
        self.k.set(k)
        self.reset()

    def reset(self):
        self.s = 0.
        self.last = time.perf_counter()

    def toggle(self):
        self.playing = not self.playing
        self.toggle_btn.config(text="暂停" if self.playing else "继续")

    def tick(self):
        now = time.perf_counter()
        k, v = round(self.k.get(), 2), round(self.v.get(), 2)
        length = min(3.3, 4.8/abs(k)) if k else 3.3
        if self.playing:
            self.s = (self.s + min(now-self.last, .1)*v) % length
        self.last = now
        self.draw(k, v, length)
        self.root.after(32, self.tick)

    def draw(self, k, v, length):
        vl, vr = wheel_speeds(k, v)
        radius = f"{1/abs(k):.2f} m" if k else "∞（直线）"
        self.readout.config(text=f"κ = {k:+.2f} m⁻¹    R = {radius}    v = {v:.2f} m/s"
                                 f"    左轮 {vl:.3f}    右轮 {vr:.3f}    差值 {vr-vl:+.3f} m/s")
        c = self.c
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        scale = max(1, min(w/5.1, h/4.4))
        ox, oy = w*.32, h*.50

        def pixel(x, y):
            return ox+x*scale, oy-y*scale

        for i in range(-12, 17):
            x, y = pixel(i/4, i/4)
            c.create_line(x, 0, x, h, fill="#e6edf5")
            c.create_line(0, y, w, y, fill="#e6edf5")
        c.create_line(0, oy, w, oy, fill="#cfdae7")
        c.create_line(ox, 0, ox, h, fill="#cfdae7")

        def trail(offset, end, color, width, dash=None):
            p = []
            for i in range(101):
                x, y, a = pose(k, end*i/100)
                p.extend(pixel(x-offset*m.sin(a), y+offset*m.cos(a)))
            c.create_line(*p, fill=color, width=width, dash=dash)

        trail(D/2, length, BLUE, 1, (4, 4))
        trail(-D/2, length, ORANGE, 1, (4, 4))
        trail(0, length, "#7f91a6", 2, (3, 4))
        if self.s > 0:
            trail(0, self.s, "#243850", 3)
        x, y, a = pose(k, self.s)

        def local(forward, left):
            return pixel(x+forward*m.cos(a)-left*m.sin(a), y+forward*m.sin(a)+left*m.cos(a))

        if k and abs(1/k)*scale < h*.46:
            cx, cy = pixel(0, 1/k)
            c.create_line(cx, cy, *pixel(x, y), fill="#8796a8", dash=(5, 5))
            c.create_oval(cx-3, cy-3, cx+3, cy+3, fill="#34445a", outline="")
            c.create_text(cx+8, cy-10, text="转弯圆心", anchor="w", fill="#34445a")
        c.create_polygon(*local(.17, 0), *local(-.11, .08), *local(-.11, -.08),
                         fill="#243850", outline="white")
        for offset, color, speed in [(D/2, BLUE, vl), (-D/2, ORANGE, vr)]:
            c.create_line(*local(-.10, offset), *local(.07, offset), fill=color, width=6,
                          capstyle=tk.ROUND)
            c.create_line(*local(.09, offset), *local(.12+.30*speed, offset),
                          fill=color, width=2, arrow=tk.LAST)
        c.create_text(14, 15, text="● 左轮轨迹", fill=BLUE, anchor="nw")
        c.create_text(100, 15, text="● 右轮轨迹", fill=ORANGE, anchor="nw")
        c.create_text(14, h-14, text="v右 − v左 = d · v · κ     轮距 d = 0.20 m",
                      fill="#243850", anchor="sw")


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
                    app.toggle()
                    for k in [1, 0, -1, 2, -2]:
                        app.preset(k)
                        app.s = .5
                        app.draw(k, .5, 2)
                        assert len(app.c.find_all()) > 20
                    checked.append(True)
                finally:
                    root.destroy()
            root.after(250, check)
        root.mainloop()
        if "--smoke-test" in sys.argv:
            assert checked
            print("Car Tk window and drawing PASS")
