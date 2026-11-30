import argparse

from ..common.config import load_config
from ..common.io import save_json
from ..common.models import load_tokenizer
from ..common.paths import out_file, smoke
from ..common.progress import log
from . import banks, bench, data, distill, quality


def tokenizer_checks(cfg):
    t = load_tokenizer(cfg["target"]["name"], cfg["target"]["revision"])
    d = load_tokenizer(cfg["draft"]["name"], cfg["draft"]["revision"])
    items = data.test_set(cfg)[:10] + data.math_train(cfg)[:5]
    enc_t = [data.prompt_ids(cfg, t, it) for it in items]
    enc_d = [data.prompt_ids(cfg, d, it) for it in items]
    save_json(out_file("task3", "checks", "tokenizers.json"), dict(
        vocab_equal=t.get_vocab() == d.get_vocab(), chat_template_equal=t.chat_template == d.chat_template, prompts_checked=len(items),
        prompt_ids_equal=enc_t == enc_d, eos_target=[t.convert_tokens_to_ids(x) for x in cfg["eos_tokens"]],
        eos_draft=[d.convert_tokens_to_ids(x) for x in cfg["eos_tokens"]], example=t.decode(enc_t[0]),
    ))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--seed", type=int)
    p.add_argument("--method")
    p.add_argument("--name")
    a = p.parse_args()
    cfg = load_config("task3")
    if a.cmd == "data":
        if smoke():
            from ..common.smoke import model_path
            model_path(cfg["target"]["name"])
            model_path(cfg["draft"]["name"])
            data.build_smoke(cfg)
        else:
            data.build_course(cfg)
        tokenizer_checks(cfg)
    elif a.cmd == "course-banks":
        if smoke():
            log("smoke mode: course prefix banks replaced by locally generated banks")
            return
        from ..common import course
        if not course.has(course.BANKS):
            course.setup("--prefix-banks")
        save_json(out_file("task3", "checks", "course_banks.json"), dict(imported=banks.import_course(cfg), revisions=course.revisions(),
                                                                         runner="atml.common.course_shim (generate(generator=g) seeds torch from g.initial_seed())"))
    elif a.cmd == "sampler-tests":
        bench.sampler_tests(cfg)
    elif a.cmd == "pool":
        distill.teacher_pool(cfg, a.seed)
    elif a.cmd == "distill":
        distill.train(cfg, a.method, a.seed)
    elif a.cmd == "merge":
        distill.merge(cfg, a.method, a.seed)
    elif a.cmd == "bank":
        banks.make(cfg, a.name)
    elif a.cmd == "bank-metrics":
        banks.evaluate(cfg, a.name)
    elif a.cmd == "spec":
        bench.run(cfg, a.name)
    elif a.cmd == "unmerged":
        bench.unmerged(cfg, a.name)
    elif a.cmd == "quality":
        quality.run(cfg, a.name)
    elif a.cmd == "report":
        from .report import report
        report(cfg)
    else:
        raise ValueError(a.cmd)


if __name__ == "__main__":
    main()
