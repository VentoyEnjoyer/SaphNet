"""
Structural verification experiments for SIM variants.

Checks:
1. Numerical gradient checking (torch.autograd.gradcheck) on VariantSIMLayer
   using a small token count so the Jacobian is tractable.
2. Degree-normalization behavior comparison (gate_sum vs mask_sum).
3. Deterministic evaluation in eval mode.
4. Gradient norm behavior at different SIM depths.
5. Self-interaction effect on outputs.
6. Bias effect on parameter count.

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.exp_structural
"""

import torch

from experiments.variants import VariantConfig, VariantSIMLayer, VariantModel


def make_inputs(cfg: VariantConfig, B: int, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    S, P, R = cfg.num_squares, cfg.num_pieces, cfg.relationship_dim
    squares = torch.randn(B, S, cfg.hidden_dim, generator=g, device=device)
    pieces = torch.randn(B, P, cfg.hidden_dim, generator=g, device=device)
    piece_mask = torch.ones(B, P, dtype=torch.bool, device=device)
    sq_sq = torch.randn(B, S, S, R, generator=g, device=device) * 0.3
    sq_pc = torch.randn(B, S, P, R, generator=g, device=device) * 0.3
    pc_sq = torch.randn(B, P, S, R, generator=g, device=device) * 0.3
    pc_pc = torch.randn(B, P, P, R, generator=g, device=device) * 0.3
    return squares, pieces, piece_mask, sq_sq, sq_pc, pc_sq, pc_pc


def test_gradcheck():
    print("=" * 78)
    print("1. NUMERICAL GRADIENT CHECK (torch.autograd.gradcheck, float64)")
    print("=" * 78)
    print(f"{'config':44s} {'result':8s}")
    small = dict(num_squares=6, num_pieces=4, hidden_dim=4, relationship_dim=3)
    for residual in ["post_ln", "pre_ln"]:
        for degree_mode in ["gate_sum", "mask_sum"]:
            for param_mode in ["shared", "cross_split", "independent"]:
                cfg = VariantConfig(**small, param_mode=param_mode, degree_mode=degree_mode,
                                    residual=residual, piece_self=True, dropout=0.0,
                                    use_bias=True)
                layer = VariantSIMLayer(cfg).double()
                torch.manual_seed(0)
                for p in layer.parameters():
                    torch.nn.init.normal_(p, std=0.5)
                raw = make_inputs(cfg, 1, torch.device("cpu"), seed=7)
                mask = raw[2]
                sq_in = raw[0].double().clone().requires_grad_(True)
                pc_in = raw[1].double().clone().requires_grad_(True)
                reld = tuple(t.double().clone().requires_grad_(True) for t in raw[3:])

                # gradcheck cannot handle non-float positional args in this
                # PyTorch version -> close over the bool mask with a wrapper.
                def wrapped(sq_t, pc_t, sqsq_t, sqpc_t, pcsq_t, pcpc_t,
                            _layer=layer, _mask=mask):
                    return _layer(sq_t, pc_t, _mask, sqsq_t, sqpc_t, pcsq_t, pcpc_t)

                try:
                    passed = torch.autograd.gradcheck(
                        wrapped, (sq_in, pc_in, *reld), eps=1e-6, atol=1e-4,
                        rtol=1e-3, raise_exception=True,
                    )
                except Exception as e:  # noqa: BLE001
                    passed = False
                    print(f"  residual={residual} degree={degree_mode} params={param_mode:11s} "
                          f"EXCEPTION {type(e).__name__}: {str(e)[:120]}")
                    continue
                label = f"residual={residual} deg={degree_mode} params={param_mode}"
                print(f"  {label:42s} {'PASS' if passed else 'FAIL':8s}")


def test_degree_norm():
    print("\n" + "=" * 78)
    print("2. DEGREE NORMALIZATION: gate_sum vs mask_sum (message scale check)")
    print("=" * 78)
    cfg_base = dict(num_squares=16, num_pieces=8, hidden_dim=16, relationship_dim=4,
                    param_mode="shared", residual="post_ln", dropout=0.0, use_bias=True)
    B = 1
    print(f"{'n_valid':>8s} {'|M|gate_sum':>12s} {'|M|mask_sum':>12s} {'max|diff|':>10s}")
    for n_valid in [1, 4, 8]:
        cfg_g = VariantConfig(**cfg_base, degree_mode="gate_sum")
        cfg_m = VariantConfig(**cfg_base, degree_mode="mask_sum")
        torch.manual_seed(3)
        lg = VariantSIMLayer(cfg_g).double()
        lm = VariantSIMLayer(cfg_m).double()
        lm.load_state_dict(lg.state_dict())
        pm = torch.zeros(B, cfg_base["num_pieces"], dtype=torch.bool)
        pm[:, :n_valid] = True
        cfg_g.num_pieces = cfg_base["num_pieces"]
        raw = make_inputs(VariantConfig(**cfg_base), B, torch.device("cpu"), seed=11)
        squares, pieces = raw[0].double(), raw[1].double()
        sq_sq, sq_pc, pc_sq, pc_pc = (t.double() for t in raw[3:])
        with torch.no_grad():
            # measure raw aggregate message M (not the full update) for pieces
            def raw_message(layer, cfg):
                sq_pc_e = layer.rel_encoder(sq_pc).transpose(1, 2)
                mask = pm.unsqueeze(1).expand(B, cfg.num_squares, cfg.num_pieces).transpose(1, 2)
                return layer._gate_and_message(
                    layer.pathway_params[0], pieces, squares, sq_pc_e, mask)
            Mg = raw_message(lg, cfg_g)
            Mm = raw_message(lm, cfg_m)
        print(f"{n_valid:>8d} {Mg[:, :n_valid].abs().mean().item():>12.5f} "
              f"{Mm[:, :n_valid].abs().mean().item():>12.5f} "
              f"{(Mg - Mm).abs().max().item():>10.5f}")

    print("\n  Interpretation: gates start near sigmoid(~0)=0.5, so")
    print("  gate_sum degree ~ n_valid/2 while mask_sum degree = n_valid.")
    print("  mask_sum normalization is independent of learned gate magnitudes.")


def test_gradient_norms_by_depth():
    print("\n" + "=" * 78)
    print("3. GRADIENT NORMS BY SIM DEPTH (full model, random data)")
    print("=" * 78)
    cfg_base = dict(num_squares=16, num_pieces=8, hidden_dim=32, relationship_dim=6,
                    param_mode="independent", use_bias=True, dropout=0.0, degree_mode="mask_sum")
    print(f"{'residual':8s} {'depth':>6s} {'emb|g|':>10s} {'blk0|g|':>10s} {'blkLast|g|':>11s}")
    for residual in ["post_ln", "pre_ln"]:
        for depth in [1, 2, 4, 8, 12]:
            vcfg = VariantConfig(**cfg_base, residual=residual)
            torch.manual_seed(5)
            model = VariantModel(hidden_dim=32, relationship_dim=6, num_blocks=depth, cfg=vcfg)
            B = 2
            si = torch.arange(16).unsqueeze(0).expand(B, 16)
            pi = torch.randint(0, 12, (B, 8))
            pm = torch.ones(B, 8, dtype=torch.bool)
            g = torch.Generator().manual_seed(6)
            rel = (torch.randn(B, 16, 16, 6, generator=g),
                   torch.randn(B, 16, 8, 6, generator=g),
                   torch.randn(B, 8, 16, 6, generator=g),
                   torch.randn(B, 8, 8, 6, generator=g))
            out = model(si, pi, pm, *rel)
            out.sum().backward()
            emb = [p.grad.norm().item() for n, p in model.named_parameters()
                   if p.grad is not None and "embedding" in n]
            b0 = [p.grad.norm().item() for n, p in model.named_parameters()
                  if p.grad is not None and n.startswith("blocks.0.")]
            bl = [p.grad.norm().item() for n, p in model.named_parameters()
                  if p.grad is not None and n.startswith(f"blocks.{depth-1}.")]
            print(f"{residual:8s} {depth:>6d} {sum(emb)/len(emb):>10.5f} "
                  f"{sum(b0)/len(b0):>10.5f} {sum(bl)/len(bl):>11.5f}")


def test_determinism():
    print("\n" + "=" * 78)
    print("4. DETERMINISTIC EVALUATION")
    print("=" * 78)
    vcfg = VariantConfig(num_squares=16, num_pieces=8, hidden_dim=32, relationship_dim=6,
                         param_mode="independent", use_bias=True, dropout=0.1)
    torch.manual_seed(1)
    model = VariantModel(hidden_dim=32, relationship_dim=6, num_blocks=2, cfg=vcfg)
    model.eval()
    B = 4
    si = torch.arange(16).unsqueeze(0).expand(B, 16)
    pi = torch.randint(0, 12, (B, 8))
    pm = torch.ones(B, 8, dtype=torch.bool)
    g = torch.Generator().manual_seed(9)
    rel = (torch.randn(B, 16, 16, 6, generator=g) * 0.3,
           torch.randn(B, 16, 8, 6, generator=g) * 0.3,
           torch.randn(B, 8, 16, 6, generator=g) * 0.3,
           torch.randn(B, 8, 8, 6, generator=g) * 0.3)
    with torch.no_grad():
        o1 = model(si, pi, pm, *rel)
        o2 = model(si, pi, pm, *rel)
    print(f"  eval-mode identical outputs: {torch.equal(o1, o2)} "
          f"(max diff {(o1-o2).abs().max().item():.2e})")
    model.train()
    t1 = model(si, pi, pm, *rel)
    t2 = model(si, pi, pm, *rel)
    print(f"  train-mode outputs differ (dropout active): {not torch.equal(t1, t2)} "
          f"(max diff {(t1-t2).abs().max().item():.2e})")


def test_self_interaction():
    print("\n" + "=" * 78)
    print("5. PIECE-PIECE SELF-INTERACTIONS on/off")
    print("=" * 78)
    cfg_base = dict(num_squares=16, num_pieces=8, hidden_dim=32, relationship_dim=6,
                    param_mode="cross_split", use_bias=True, dropout=0.0, degree_mode="mask_sum")
    B = 3
    si = torch.arange(16).unsqueeze(0).expand(B, 16)
    pi = torch.randint(0, 12, (B, 8))
    pm = torch.ones(B, 8, dtype=torch.bool)
    g = torch.Generator().manual_seed(13)
    rel = (torch.randn(B, 16, 16, 6, generator=g) * 0.3,
           torch.randn(B, 16, 8, 6, generator=g) * 0.3,
           torch.randn(B, 8, 16, 6, generator=g) * 0.3,
           torch.randn(B, 8, 8, 6, generator=g) * 0.3)
    outs = {}
    for piece_self in [True, False]:
        vcfg = VariantConfig(**cfg_base, piece_self=piece_self)
        torch.manual_seed(2)
        model = VariantModel(hidden_dim=32, relationship_dim=6, num_blocks=2, cfg=vcfg)
        model.eval()
        with torch.no_grad():
            outs[piece_self] = model(si, pi, pm, *rel)
    print(f"  max output difference self on/off: {(outs[True]-outs[False]).abs().max().item():.6f}")
    print("  (magnitude shows how much the diagonal self-feature contributes)")


def test_bias_param_count():
    print("\n" + "=" * 78)
    print("6. BIAS AND PARAM-MODE EFFECT ON PARAMETER COUNT")
    print("=" * 78)
    for param_mode in ["shared", "cross_split", "independent"]:
        for use_bias in [False, True]:
            cfg = VariantConfig(num_squares=64, num_pieces=32, hidden_dim=64,
                                relationship_dim=12, param_mode=param_mode,
                                use_bias=use_bias, dropout=0.0)
            model = VariantModel(hidden_dim=64, relationship_dim=12, num_blocks=2, cfg=cfg)
            print(f"  param_mode={param_mode:11s} use_bias={use_bias!s:5s}: "
                  f"{model.count_parameters():>9,} params")


if __name__ == "__main__":
    test_gradcheck()
    test_degree_norm()
    test_gradient_norms_by_depth()
    test_determinism()
    test_self_interaction()
    test_bias_param_count()
    print("\nStructural experiments complete.")