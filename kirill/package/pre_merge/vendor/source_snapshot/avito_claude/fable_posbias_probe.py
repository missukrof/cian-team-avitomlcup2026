import numpy as np, json, torch

PACK = "work/tmp/avito_claude/packed"
ck = torch.load(
    "runs/main_t4c4/snapshots/c1/model.pt", map_location="cpu", weights_only=False
)
pb = ck["state_dict"]["pos_bias.weight"].numpy().ravel()
out = {
    "learned_pos_bias_0_to_50": [
        round(float(pb[i] - pb[0]), 3)
        for i in (0, 1, 2, 4, 9, 19, 29, 49, 99, 149, 199, 299)
    ]
}
d = json.load(open("logs/fable_train_probe2.json"))["exam_by_len"]
# эмпирический логит-сдвиг по позиции относительно pos 0 внутри корзины длины
idx = [0, 1, 2, 4, 9, 19, 29, 49, 99, 149, 199]


def logit(p):
    p = min(max(p, 1e-4), 0.5)
    return np.log(p / (1 - p))


out["empirical_logit_shift_by_len"] = {
    k: [
        round(logit(v["ctr_pos"][i]) - logit(v["ctr_pos"][0]), 2)
        if v["ctr_pos"][i] > 0
        else None
        for i in range(len(idx))
    ]
    for k, v in d.items()
}
out["positions"] = idx
json.dump(out, open("logs/fable_posbias_probe.json", "w"), indent=1)
print(json.dumps(out, indent=1))
