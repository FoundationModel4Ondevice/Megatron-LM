#!/usr/bin/env python3
"""MoE baseline 파라미터 수 추정 — Galvatron launch_moe.sh 의 추정식(research/runs/tools/est_galvatron.py)을 옮긴 것.

바뀐 점: vocab 64,512 → 128,256(Llama-3.2-1B, tied), 소형 파라미터(norm·QK-norm)는 상수로 둔다.
  Galvatron 은 64k-vocab dense 로그(601,689,344)에서 역산했다. L24/h1280/q16/kv2 에서 그 값은 68,864
  (= L*(2H + 2D) + H: 층마다 pre-attn·pre-MLP RMSNorm, q/k layernorm, 마지막 final norm)이다.

Megatron 이 로그에 찍는 값은 "number of parameters on (tensor, gtp_remat, pipeline) model parallel rank"
(megatron/training/models/dist_utils.py) — rank 로컬 합이라 routed expert 는 EP 샤드(routed/EP)만 들어간다.
여기서 logged = non_expert + routed // EP 로 계산한다.

사용:
  python estimate_params.py                      # 프리셋별 값 출력
  python estimate_params.py --write ../expected_params.json
"""
import argparse
import json
import sys

V = 128256  # Llama-3.2-1B vocab (128 의 배수라 Megatron 의 vocab padding 없음, TP 1)
D = 128     # head dim
SMALL_L24H1280 = 68_864  # Galvatron dense 로그에서 역산한 소형 파라미터(이 구조 전용)


def layer_pattern(freq, num_layers):
    """Megatron --moe-layer-freq 해석: 리스트 식이면 그대로, 정수 N 이면 i % N == 0 인 층이 MoE."""
    if isinstance(freq, str) and '[' in freq:
        pattern = eval(freq, {'__builtins__': {}})  # 예: "[0]*1+[1]*23"
    else:
        pattern = [1 if i % int(freq) == 0 else 0 for i in range(num_layers)]
    assert len(pattern) == num_layers, f"moe-layer-freq 패턴 길이 {len(pattern)} != layers {num_layers}"
    return pattern


def estimate(hidden=1280, layers=24, ffn=4096, heads=16, kv=2, num_experts=0, topk=0,
             moe_ffn=0, shared_ffn=0, ep=1, moe_layer_freq=None, vocab=V, gate_in=None):
    H, L = hidden, layers
    attn = L * (H * heads * D + 2 * H * kv * D + heads * D * H)
    emb = vocab * H  # tied: 출력층이 임베딩을 공유
    if (H, L, heads, kv) == (1280, 24, 16, 2):
        small = SMALL_L24H1280
    else:
        small = L * (2 * H + 2 * D) + H
    if num_experts == 0:
        total = attn + emb + small + L * 3 * H * ffn
        return {'total': total, 'active': total, 'logged_per_rank': total}
    pattern = layer_pattern(moe_layer_freq, L)
    Lm = sum(pattern)
    Ld = L - Lm
    dense_ffn = Ld * 3 * H * ffn
    shared = Lm * 3 * H * shared_ffn
    # gate_in: router 입력 폭(기본 H). Oracle A 는 attention 출력 a_t(heads x D = 2048), Oracle B 는 gate 없음(0).
    gates = Lm * num_experts * (H if gate_in is None else gate_in)
    expert = 3 * H * moe_ffn
    routed = Lm * num_experts * expert
    non_expert = attn + emb + small + dense_ffn + shared + gates
    assert routed % ep == 0
    return {
        'total': non_expert + routed,
        'active': non_expert + Lm * topk * expert,
        'logged_per_rank': non_expert + routed // ep,
    }


# 프리셋별 구조(presets/*.sh 와 같은 값). 새 프리셋을 만들면 여기에도 추가하고 --write 로 json 을 다시 만든다.
PRESETS = {
    'dense': dict(),
    'token': dict(num_experts=64, topk=4, moe_ffn=768, shared_ffn=1024, ep=8, moe_layer_freq='[0]*1+[1]*23'),
    # chunk 라우팅(B2)은 라우터 파라미터를 더하지 않는다: token 과 같은 값
    'hidden_avg': dict(num_experts=64, topk=4, moe_ffn=768, shared_ffn=1024, ep=8, moe_layer_freq='[0]*1+[1]*23'),
    'next_moe': dict(num_experts=64, topk=4, moe_ffn=768, shared_ffn=1024, ep=8, moe_layer_freq='[0]*1+[1]*23'),
    # Ours(C3): <chunk> 마커는 vocab 안의 id(128002)라 임베딩이 늘지 않고, 마커 라우팅은 라우터 파라미터를 더하지 않는다.
    'ours_1x23': dict(num_experts=64, topk=4, moe_ffn=768, shared_ffn=1024, ep=8, moe_layer_freq='[0]*1+[1]*23'),
    'ours_6x18': dict(num_experts=64, topk=4, moe_ffn=768, shared_ffn=1024, ep=8, moe_layer_freq='[0]*6+[1]*18'),
    # Stepped(D2): 층별 gate(18 x 64 x 1280)가 없고 마스크 생성기 Linear(1280 -> 18 x 64)가 있다. 수가 같아서
    #   gates 항이 그대로 생성기 크기다(18 x 64 x 1280 = 1,474,560): ours_6x18 과 같은 값.
    'stepped': dict(num_experts=64, topk=4, moe_ffn=768, shared_ffn=1024, ep=8, moe_layer_freq='[0]*6+[1]*18'),
    # Lory(E1/E2): expert 16 x 3072 를 segment 마다 merge -> 토큰당 merge FFN 1개(topk=1 로 active 계산) + shared 1024.
    #   라우터 Linear(1280 -> E) 가 gates 항. EP 1 이라 로그 값 = total.
    #   warmup(E2): 같은 구조에 expert 1개 = dense FFN 폭(3072 + 1024) + 라우터 1행(23 x 1280).
    'lory_warmup': dict(num_experts=1, topk=1, moe_ffn=3072, shared_ffn=1024, ep=1, moe_layer_freq='[0]*1+[1]*23'),
    'lory': dict(num_experts=16, topk=1, moe_ffn=3072, shared_ffn=1024, ep=1, moe_layer_freq='[0]*1+[1]*23'),
    # Oracle-MoE(설계 docs/plans/2026-12-25-oracle-moe-design.md): token 과 같은 구조에 라우터만 다르다.
    #   oracle_a(StickyMoE 단순화판): 학습 gate Linear(2048 -> 64) on a_t -> token + 23 x 64 x (2048 - 1280) = +1,130,496.
    #   oracle_b(고정 중심): gate 없음 -> token - 23 x 64 x 1280 = -1,884,160. oracle 버퍼(23 x (2048 + 2048x64 + 64x64))는
    #   파라미터가 아니다(로그 값에 안 들어감).
    'oracle_a': dict(num_experts=64, topk=4, moe_ffn=768, shared_ffn=1024, ep=8, moe_layer_freq='[0]*1+[1]*23',
                     gate_in=16 * D),
    'oracle_b': dict(num_experts=64, topk=4, moe_ffn=768, shared_ffn=1024, ep=8, moe_layer_freq='[0]*1+[1]*23',
                     gate_in=0),
}


ALT_EP = (4, 2, 1)


def build_expected():
    out = {}
    for name, kw in PRESETS.items():
        out[name] = {**estimate(**kw), 'ep': kw.get('ep', 1)}
    # EP 8 프리셋의 다른 EP(launch.sh MOE_EP; 키 <name>_ep<k>). 기본 EP 는 8 그대로 — EP 비교 smoke 용(F1).
    for name, kw in PRESETS.items():
        if kw.get('ep') == 8:
            for k in ALT_EP:
                out[f'{name}_ep{k}'] = {**estimate(**{**kw, 'ep': k}), 'ep': k}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--write', help='expected_params.json 경로')
    args = ap.parse_args(argv)
    exp = build_expected()
    for name, v in exp.items():
        print(f"{name:8s} total {v['total']:,}  active {v['active']:,}  logged(rank, EP {v['ep']}) {v['logged_per_rank']:,}")
    if args.write:
        with open(args.write, 'w') as f:
            json.dump(exp, f, indent=2)
            f.write('\n')
        print(f'wrote {args.write}')


if __name__ == '__main__':
    sys.exit(main())
