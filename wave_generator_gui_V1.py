import sys
import subprocess
import tempfile
import wave

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


def make_frequency_profile(sample_rate, duration, mode, freq, start_freq, end_freq, sweep_time):
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate

    if mode == "constant":
        f_t = np.full_like(t, float(freq), dtype=float)
    elif mode == "sweep":
        sweep_time = max(float(sweep_time), 1e-9)
        slope = (end_freq - start_freq) / sweep_time
        f_t = np.where(t <= sweep_time, start_freq + slope * t, end_freq)
        f_t = np.maximum(f_t, 0.0)
    else:
        raise ValueError("mode must be 'constant' or 'sweep'")

    return t, f_t


def frequency_to_phase(f_t, sample_rate):
    return 2.0 * np.pi * np.cumsum(f_t) / sample_rate


def generate_base_wave(phase, wave_type="sine", duty=0.5):
    duty = np.clip(float(duty), 1e-4, 0.9999)
    cycle_pos = (phase / (2.0 * np.pi)) % 1.0

    if wave_type == "sine":
        return np.sin(phase)
    elif wave_type == "square":
        return np.where(cycle_pos < duty, 1.0, -1.0)
    elif wave_type == "triangle":
        y = 4.0 * np.abs(cycle_pos - 0.5) - 1.0
        return -y
    else:
        raise ValueError("wave_type must be 'sine', 'square', or 'triangle'")


def apply_postprocess(y, transform_mode="none", amplitude=0.5, offset=0.0):
    if transform_mode == "none":
        z = y
    elif transform_mode == "abs":
        z = np.abs(y)
    elif transform_mode == "neg_abs":
        z = -np.abs(y)
    else:
        raise ValueError("transform_mode must be 'none', 'abs', or 'neg_abs'")

    return amplitude * z + offset


def build_signal(
    wave_type="sine",
    mode="constant",
    freq=440.0,
    start_freq=0.0,
    end_freq=440.0,
    sweep_time=1.0,
    duration=2.0,
    sample_rate=44100,
    amplitude=0.5,
    offset=0.0,
    duty=0.5,
    transform_mode="none",
):
    t, f_t = make_frequency_profile(
        sample_rate=sample_rate,
        duration=duration,
        mode=mode,
        freq=freq,
        start_freq=start_freq,
        end_freq=end_freq,
        sweep_time=sweep_time,
    )

    phase = frequency_to_phase(f_t, sample_rate)
    y_raw = generate_base_wave(phase, wave_type=wave_type, duty=duty)
    y = apply_postprocess(y_raw, transform_mode, amplitude, offset)
    y_audio = np.clip(y, -1.0, 1.0)

    return t, f_t, y_raw, y, y_audio


def save_wav_to_path(y_audio, sample_rate, wav_path):
    y_int16 = (np.clip(y_audio, -1.0, 1.0) * 32767).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(y_int16.tobytes())


def save_temp_wav(y_audio, sample_rate):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav_path = tmp.name
    tmp.close()

    save_wav_to_path(y_audio, sample_rate, wav_path)

    return wav_path


def play_wav(wav_path):
    if sys.platform.startswith("win"):
        import winsound
        winsound.PlaySound(str(wav_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
    elif sys.platform == "darwin":
        subprocess.Popen(["afplay", str(wav_path)])
    else:
        subprocess.Popen(["aplay", str(wav_path)])


class WaveGeneratorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("波形発生GUI")
        self.root.geometry("850x760")

        self.wave_type = tk.StringVar(value="sine")
        self.mode = tk.StringVar(value="constant")
        self.freq = tk.DoubleVar(value=440.0)
        self.start_freq = tk.DoubleVar(value=0.0)
        self.end_freq = tk.DoubleVar(value=440.0)
        self.sweep_time = tk.DoubleVar(value=1.0)
        self.duration = tk.DoubleVar(value=2.0)
        self.sample_rate = tk.IntVar(value=44100)
        self.amplitude = tk.DoubleVar(value=0.5)
        self.offset = tk.DoubleVar(value=0.0)
        self.duty = tk.DoubleVar(value=0.5)
        self.transform_mode = tk.StringVar(value="none")

        self.last_signal = None
        self.last_wav_path = None

        self.make_widgets()
        self.update_visibility()
        self.generate_only()

    def make_widgets(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill="both", expand=True)

        main_frame.columnconfigure(0, weight=0)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(17, weight=1)

        ttk.Label(
            main_frame,
            text="波形発生GUI",
            font=("", 14, "bold")
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        self.add_combo(
            main_frame, 1, "波形", self.wave_type,
            [("正弦波", "sine"), ("矩形波", "square"), ("三角波", "triangle")]
        )

        self.add_combo(
            main_frame, 2, "モード", self.mode,
            [("一定周波数", "constant"), ("スイープ", "sweep")]
        )

        self.freq_row = self.add_entry(main_frame, 3, "周波数 [Hz]", self.freq)
        self.start_row = self.add_entry(main_frame, 4, "開始周波数 [Hz]", self.start_freq)
        self.end_row = self.add_entry(main_frame, 5, "終了周波数 [Hz]", self.end_freq)
        self.sweep_row = self.add_entry(main_frame, 6, "到達時間 [s]", self.sweep_time)

        self.add_entry(main_frame, 7, "全長 [s]", self.duration)

        self.add_combo(
            main_frame, 8, "標本化周波数 [Hz]", self.sample_rate,
            [(str(x), x) for x in [8000, 16000, 22050, 44100, 48000, 96000]]
        )

        self.add_entry(main_frame, 9, "振幅", self.amplitude)
        self.add_entry(main_frame, 10, "オフセット", self.offset)

        self.duty_row = self.add_entry(main_frame, 11, "デューティー比", self.duty)

        self.add_combo(
            main_frame, 12, "変換", self.transform_mode,
            [("なし", "none"), ("絶対値", "abs"), ("マイナス絶対値", "neg_abs")]
        )

        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=13, column=0, columnspan=2, sticky="w", pady=10)

        ttk.Button(button_frame, text="生成", command=self.generate_only).pack(side="left", padx=(0, 5))
        ttk.Button(button_frame, text="生成して再生", command=self.generate_and_play).pack(side="left", padx=5)
        ttk.Button(button_frame, text="WAV保存", command=self.save_current_wav).pack(side="left", padx=5)

        self.status = tk.Text(main_frame, height=7, width=90)
        self.status.grid(row=14, column=0, columnspan=2, sticky="ew", pady=(0, 10))

        self.fig = Figure(figsize=(8, 4), dpi=100)
        self.ax_wave = self.fig.add_subplot(211)
        self.ax_freq = self.fig.add_subplot(212)

        self.canvas = FigureCanvasTkAgg(self.fig, master=main_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=17, column=0, columnspan=2, sticky="nsew")

        self.wave_type.trace_add("write", lambda *args: self.update_visibility())
        self.mode.trace_add("write", lambda *args: self.update_visibility())

    def add_entry(self, frame, row, label, variable):
        lab = ttk.Label(frame, text=label)
        ent = ttk.Entry(frame, textvariable=variable, width=22)

        lab.grid(row=row, column=0, sticky="w", pady=3)
        ent.grid(row=row, column=1, sticky="w", pady=3)

        return lab, ent

    def add_combo(self, frame, row, label, variable, options):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=3)

        display_values = [x[0] for x in options]
        value_map = {x[0]: x[1] for x in options}
        reverse_map = {x[1]: x[0] for x in options}

        display_var = tk.StringVar(value=reverse_map.get(variable.get(), display_values[0]))

        combo = ttk.Combobox(
            frame,
            textvariable=display_var,
            values=display_values,
            state="readonly",
            width=20,
        )
        combo.grid(row=row, column=1, sticky="w", pady=3)

        def on_select(*args):
            variable.set(value_map[display_var.get()])

        display_var.trace_add("write", on_select)

    def update_visibility(self):
        is_square = self.wave_type.get() == "square"
        is_sweep = self.mode.get() == "sweep"

        for w in self.duty_row:
            w.grid() if is_square else w.grid_remove()

        for w in self.freq_row:
            w.grid_remove() if is_sweep else w.grid()

        for row in [self.start_row, self.end_row, self.sweep_row]:
            for w in row:
                w.grid() if is_sweep else w.grid_remove()

    def get_signal(self):
        return build_signal(
            wave_type=self.wave_type.get(),
            mode=self.mode.get(),
            freq=self.freq.get(),
            start_freq=self.start_freq.get(),
            end_freq=self.end_freq.get(),
            sweep_time=self.sweep_time.get(),
            duration=self.duration.get(),
            sample_rate=self.sample_rate.get(),
            amplitude=self.amplitude.get(),
            offset=self.offset.get(),
            duty=self.duty.get(),
            transform_mode=self.transform_mode.get(),
        )

    def draw_graphs(self, t, f_t, y):
        self.ax_wave.clear()
        self.ax_freq.clear()

        show_sec = min(float(self.duration.get()), 0.03)
        n_show = max(1, int(show_sec * int(self.sample_rate.get())))

        self.ax_wave.plot(t[:n_show], y[:n_show])
        self.ax_wave.set_title("Output waveform, initial segment")
        self.ax_wave.set_xlabel("Time [s]")
        self.ax_wave.set_ylabel("Amplitude")
        self.ax_wave.grid(True)

        if self.mode.get() == "sweep":
            self.ax_freq.plot(t, f_t)
            self.ax_freq.set_title("Frequency profile")
            self.ax_freq.set_xlabel("Time [s]")
            self.ax_freq.set_ylabel("Frequency [Hz]")
            self.ax_freq.grid(True)
        else:
            self.ax_freq.plot(t, f_t)
            self.ax_freq.set_title("Frequency profile")
            self.ax_freq.set_xlabel("Time [s]")
            self.ax_freq.set_ylabel("Frequency [Hz]")
            self.ax_freq.grid(True)

        self.fig.tight_layout()
        self.canvas.draw()

    def make_status_text(self, wav_path=None):
        lines = [
            "波形を生成した。",
            f"波形: {self.wave_type.get()}",
            f"モード: {self.mode.get()}",
        ]

        if self.mode.get() == "constant":
            lines.append(f"周波数: {self.freq.get():.3f} Hz")
        else:
            lines.append(
                f"周波数変化: {self.start_freq.get():.3f} Hz → "
                f"{self.end_freq.get():.3f} Hz, "
                f"{self.sweep_time.get():.3f} 秒で到達"
            )

        lines.extend([
            f"全長: {self.duration.get():.3f} s",
            f"標本化周波数: {self.sample_rate.get()} Hz",
            f"振幅: {self.amplitude.get():.3f}",
            f"オフセット: {self.offset.get():.3f}",
            f"変換: {self.transform_mode.get()}",
        ])

        if self.wave_type.get() == "square":
            lines.append(f"デューティー比: {self.duty.get():.3f}")

        if wav_path is not None:
            lines.append(f"WAV: {wav_path}")

        return "\n".join(lines)

    def write_status(self, text):
        self.status.delete("1.0", tk.END)
        self.status.insert(tk.END, text)

    def generate_only(self):
        try:
            t, f_t, y_raw, y, y_audio = self.get_signal()
            self.last_signal = (t, f_t, y_raw, y, y_audio)
            self.draw_graphs(t, f_t, y)
            self.write_status(self.make_status_text())
        except Exception as e:
            messagebox.showerror("エラー", str(e))

    def generate_and_play(self):
        try:
            t, f_t, y_raw, y, y_audio = self.get_signal()
            self.last_signal = (t, f_t, y_raw, y, y_audio)

            self.draw_graphs(t, f_t, y)

            wav_path = save_temp_wav(y_audio, int(self.sample_rate.get()))
            self.last_wav_path = wav_path

            play_wav(wav_path)
            self.write_status(self.make_status_text(wav_path=wav_path))

        except Exception as e:
            messagebox.showerror("エラー", str(e))

    def save_current_wav(self):
        try:
            t, f_t, y_raw, y, y_audio = self.get_signal()

            save_path = filedialog.asksaveasfilename(
                title="WAVファイルとして保存",
                defaultextension=".wav",
                filetypes=[("WAV files", "*.wav"), ("すべてのファイル", "*.*")]
            )

            if not save_path:
                return

            save_wav_to_path(y_audio, int(self.sample_rate.get()), save_path)
            self.write_status(self.make_status_text(wav_path=save_path))

        except Exception as e:
            messagebox.showerror("エラー", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = WaveGeneratorApp(root)
    root.mainloop()