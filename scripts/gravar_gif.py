"""Grava um GIF do braço em algumas tentativas de teste (DQN, PPO ou SAC treinado, ou ações aleatórias).

Uso:
    python scripts/gravar_gif.py docs/etapa2/modelo_dqn81/modelo.zip --saida dqn81.gif
    python scripts/gravar_gif.py resultados/sac_s0/modelo.zip --saida sac.gif
    python scripts/gravar_gif.py aleatoria --saida aleatoria.gif

Num computador sem tela (servidor Linux), rode com MUJOCO_GL=osmesa ou MUJOCO_GL=egl.

Funciona em duas fases: (1) roda a política e guarda a trajetória; (2) desenha os quadros
num processo separado, sem PyTorch carregado (em alguns sistemas, PyTorch e o OpenGL de
software entram em conflito no mesmo processo).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SEMENTE_AVAL = 10_000  # mesmas tentativas de teste do avaliar.py
PULO = 3               # 1 quadro a cada 3 decisões (60 ms) → GIF em tempo real a ~17 fps


def simular(politica, tentativas):
    """Fase 1: roda a política e guarda posições das juntas, alvo e métricas a cada quadro."""
    from braco4 import Braco4Env
    from braco4.discreto import AcoesDiscretas

    base = Braco4Env()
    if politica == "aleatoria":
        env, pol, titulo = base, (lambda o: base.action_space.sample()), "Torques aleatórios"
    elif json.loads(Path(politica).with_name("config.json").read_text()).get("algoritmo") in ("PPO", "SAC"):
        import pickle
        from stable_baselines3 import PPO, SAC
        alg = json.loads(Path(politica).with_name("config.json").read_text())["algoritmo"]
        env, titulo = base, alg
        if alg == "PPO":  # PPO: reaplica a normalização da observação salva no treino
            modelo = PPO.load(politica, device="cpu")
            with open(Path(politica).with_name("vecnormalize.pkl"), "rb") as f:
                vn = pickle.load(f)
            vn.training = False
            pol = lambda o: modelo.predict(vn.normalize_obs(o), deterministic=True)[0]
        else:
            modelo = SAC.load(politica, device="cpu")
            pol = lambda o: modelo.predict(o, deterministic=True)[0]
    else:
        from stable_baselines3 import DQN
        cfg = Path(politica).with_name("config.json")
        niveis = json.loads(cfg.read_text())["niveis"] if cfg.exists() else 3
        env = AcoesDiscretas(base, niveis)
        modelo = DQN.load(politica, device="cpu")
        pol = lambda o: int(modelo.predict(o, deterministic=True)[0])
        titulo = f"DQN {env.action_space.n} ações"

    q, alvo, texto = [], [], []
    for k in tentativas:
        obs, _ = env.reset(seed=SEMENTE_AVAL + k)
        base.action_space.seed(SEMENTE_AVAL + k)
        fim, passo = False, 0
        while not fim:
            obs, r, term, trunc, info = env.step(pol(obs))
            fim = term or trunc
            passo += 1
            if passo % PULO and not fim:
                continue
            repetir = 8 if fim else 1  # pausa curta no fim de cada tentativa
            for _ in range(repetir):
                q.append(base.data.qpos.copy())
                alvo.append(base.alvo_pos.copy())
                texto.append(f"tentativa {k + 1} · t = {passo * 0.02:.1f} s · distância "
                             f"{100 * info['distancia']:.0f} cm · erro de ângulo {np.degrees(info['erro_angulo']):.0f}°")
    return titulo, np.array(q), np.array(alvo), texto


def desenhar(arquivo_npz, saida):
    """Fase 2: desenha cada quadro no MuJoCo e monta o GIF (sem PyTorch neste processo)."""
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from braco4 import Braco4Env

    dados = np.load(arquivo_npz, allow_pickle=True)
    base = Braco4Env()
    m, d = base.model, base.data
    render = mujoco.Renderer(m, 384, 512)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.42]
    cam.distance, cam.azimuth, cam.elevation = 2.5, 135, -14
    g = m.body("alvo").geomadr[0]  # alvo maior e opaco só no desenho, para aparecer no GIF
    m.geom_size[g][0] = 0.04
    m.geom_rgba[g] = [0.95, 0.45, 0.1, 1.0]

    def fonte(t):
        for nome in ["DejaVuSans.ttf", "arial.ttf"]:
            try:
                return ImageFont.truetype(nome, t)
            except OSError:
                pass
        return ImageFont.load_default()

    fg, fp = fonte(20), fonte(15)
    quadros = []
    for qpos, alvo, txt in zip(dados["q"], dados["alvo"], dados["texto"]):
        d.qpos[:] = qpos
        d.mocap_pos[0] = alvo
        mujoco.mj_forward(m, d)
        render.update_scene(d, camera=cam)
        img = Image.fromarray(render.render())
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 512, 54], fill=(19, 35, 58))
        draw.text((12, 6), str(dados["titulo"]), font=fg, fill=(245, 243, 238))
        draw.text((12, 32), str(txt), font=fp, fill=(191, 208, 228))
        quadros.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
    quadros[0].save(saida, save_all=True, append_images=quadros[1:],
                    duration=PULO * 20, loop=0, optimize=True)
    print(f"{len(quadros)} quadros → {saida}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("politica", help="caminho do modelo DQN, PPO ou SAC (.zip), 'aleatoria', ou um .npz (uso interno)")
    ap.add_argument("--saida", default="simulacao.gif")
    ap.add_argument("--tentativas", type=int, nargs="+", default=[0, 1, 2],
                    help="índices das tentativas de teste (semente 10000 + índice)")
    ap.add_argument("--desenhar", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.desenhar:
        desenhar(args.politica, args.saida)
    else:
        # a fase 1 não desenha nada: tira o OpenGL de software do caminho do PyTorch
        env_desenho = dict(os.environ)
        for var in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
            os.environ.pop(var, None)
        titulo, q, alvo, texto = simular(args.politica, args.tentativas)
        tmp = Path(tempfile.mkdtemp()) / "trajetoria.npz"
        np.savez(tmp, q=q, alvo=alvo, texto=np.array(texto), titulo=titulo)
        subprocess.run([sys.executable, __file__, str(tmp), "--saida", args.saida, "--desenhar"],
                       check=True, env=env_desenho)
