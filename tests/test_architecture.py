"""End-to-end unit tests for tw-pun-llm v3 modular architecture."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml
import pun_detector
from scripts.build_dpo_pairs import build_pairs_from_metadata
from scripts.ingest_batches import ingest
from src.inference import PunInferencePipeline
from src.phonetics import PhoneticVerifier, normalize_tl_syllable, normalize_tw_fuzzy_syllable
from src.rewards import composite_reward_fn, format_reward_fn, non_leak_reward_fn, phonetic_accuracy_reward_fn
from src.schema import ControllableGenRequest, MultiPunDetection, SinglePunDetection


class TestPhonetics(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = PhoneticVerifier()

    def test_mandarin_exact_and_tw_fuzzy(self) -> None:
        self.assertEqual(normalize_tw_fuzzy_syllable("zheng"), "zen")
        self.assertEqual(normalize_tw_fuzzy_syllable("feng"), "hen")
        r1 = self.verifier.verify_pair("打草驚舌", "打草驚蛇")
        self.assertTrue(r1["is_valid_pun_pair"])
        self.assertEqual(r1["channel"], "mandarin")
        self.assertEqual(r1["score"], 1.0)

        # Taiwan fuzzy: 獅子(shi zi) ≈ 私自(si zi)
        r2 = self.verifier.verify_pair("獅子", "私自")
        self.assertTrue(r2["is_valid_pun_pair"])
        self.assertEqual(r2["match_level"], "tw_fuzzy_homophone")

    def test_taiwanese_tl_matching(self) -> None:
        self.assertEqual(normalize_tl_syllable("khîn"), "khin")
        self.assertEqual(normalize_tl_syllable("chhài"), "tshai")
        # Purely Taiwanese homophones (unrelated in Mandarin pinyin)
        r1 = self.verifier.verify_pair("鳳梨", "旺來")
        self.assertTrue(r1["is_valid_pun_pair"])
        self.assertEqual(r1["channel"], "taiwanese")

        r2 = self.verifier.verify_pair("稻町森", "一起玩")
        self.assertTrue(r2["is_valid_pun_pair"])
        self.assertEqual(r2["channel"], "taiwanese")

    def test_en_zh_mixed_matching(self) -> None:
        r1 = self.verifier.verify_pair("厚德路", "HOTEL")
        self.assertTrue(r1["is_valid_pun_pair"])
        self.assertEqual(r1["channel"], "en_zh_mixed")

        r2 = self.verifier.verify_pair("EMO吉", "emoji")
        self.assertTrue(r2["is_valid_pun_pair"])

    def test_reject_unrelated_pair(self) -> None:
        r = self.verifier.verify_pair("台北車站", "蘋果電腦")
        self.assertFalse(r["is_valid_pun_pair"])


class TestRAGAndFacade(unittest.TestCase):
    def test_facade_detect_and_retrieve(self) -> None:
        hits = pun_detector.detect_puns("這家店的招牌叫打草驚舌，名字很有趣。")
        self.assertTrue(any(h["pun_phrase"] == "打草驚舌" and h["original_phrase"] == "打草驚蛇" for h in hits))

        neg_hits = pun_detector.detect_puns("今天天氣很好，我去台北車站搭捷運。")
        self.assertEqual(neg_hits, [])

        cands = pun_detector.retrieve_similar_words("珍奶", top_k=5)
        self.assertTrue(any(c["word"] == "真乃" for c in cands))


class TestRewardsAndInference(unittest.TestCase):
    def test_rlvr_rewards_rank_good_over_bad(self) -> None:
        good_gen = (
            "讀音拆解：嚴肅(yan su) -> 同音／近音替換詞：鹽酥(yan su)\n"
            "笑話：鹽酥雞一上桌大家立刻不嚴肅了，搶食速度比開會還快。"
        )
        fake_phonetic_gen = (
            "讀音拆解：蘋果(ping guo) -> 同音／近音替換詞：西瓜(xi gua)\n"
            "笑話：蘋果吃起來像西瓜（諧音：蘋果與西瓜同音）。"
        )
        bad_format_gen = "這是一個沒有拆解的隨便回答。"

        scores = composite_reward_fn(
            [good_gen, fake_phonetic_gen, bad_format_gen],
            task_type=["generate", "generate", "generate"],
        )
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        self.assertEqual(format_reward_fn([good_gen, bad_format_gen], task_type=["generate", "generate"]), [1.0, -1.0])
        self.assertEqual(non_leak_reward_fn([good_gen, fake_phonetic_gen], task_type=["generate", "generate"]), [0.5, -0.5])

    def test_detect_reward(self) -> None:
        pred_ok = json.dumps({
            "is_pun": True,
            "pun_phrase": "蛋定人生",
            "original_phrase": "淡定人生",
            "phonetic_match": "蛋定人生(dan ding ren sheng) ≈ 淡定人生(dan ding ren sheng)",
            "explanation": "蛋與淡同音。",
        }, ensure_ascii=False)
        pred_wrong = json.dumps({
            "is_pun": False, "pun_phrase": "", "original_phrase": "", "phonetic_match": "", "explanation": "無。"
        }, ensure_ascii=False)
        r = phonetic_accuracy_reward_fn(
            [pred_ok, pred_wrong],
            task_type=["detect_pos", "detect_pos"],
            gold_is_pun=[True, True],
            gold_pun_phrase=["蛋定人生", "蛋定人生"],
        )
        self.assertEqual(r[0], 1.5)
        self.assertEqual(r[1], -1.5)

    def test_best_of_n_pipeline_reranking(self) -> None:
        cands = [
            "讀音拆解：蘋果(ping guo) -> 同音／近音替換詞：桌子(zhuo zi)\n笑話：蘋果放在桌子上。",
            "讀音拆解：淡定(dan ding) -> 同音／近音替換詞：蛋定(dan ding)\n笑話：早餐吃荷包蛋配紅茶，開啟蛋定人生。",
        ]
        idx = {"i": 0}

        def mock_gen(sys_p: str, usr_p: str, temp: float, max_toks: int) -> str:
            out = cands[idx["i"] % len(cands)]
            idx["i"] += 1
            return out

        pipe = PunInferencePipeline(generate_fn=mock_gen)
        res = pipe.generate_best_of_n("早餐", n=2, style="招牌店名")
        self.assertIn("蛋定人生", res["best"]["output"])
        self.assertIn("風格為「招牌店名」", res["prompt"])

    def test_self_identity_fp_guard(self) -> None:
        # Simulate v1 false positive: model claims 牛肉麵店 is homophone with 牛肉麵店
        hallucinated = json.dumps({
            "is_pun": True,
            "pun_phrase": "牛肉麵店",
            "original_phrase": "牛肉麵店",
            "phonetic_match": "niu rou mian dian ≈ niu rou mian dian",
            "explanation": "牛肉麵店與牛肉麵店同音。",
        }, ensure_ascii=False)
        pipe = PunInferencePipeline(generate_fn=lambda s, u, t, m: hallucinated)
        out = pipe.detect("這間牛肉麵店開在捷運站旁邊。", use_rag=False)
        self.assertTrue(out["self_identity_filtered"])
        self.assertFalse(out["result"]["is_pun"])
        self.assertEqual(out["result"]["pun_phrase"], "")

        # RLVR must heavily penalize self-identical hallucination in both detect and generate
        r = phonetic_accuracy_reward_fn([hallucinated], task_type=["detect_neg"])
        self.assertEqual(r[0], -1.5)

        self_gen = "讀音拆解：鹽酥雞(yan su ji) -> 同音／近音替換詞：鹽酥雞(yan su ji)\n笑話：夜市鹽酥雞很香，大家排隊買鹽酥雞。"
        r_gen = phonetic_accuracy_reward_fn([self_gen], task_type=["generate"])
        self.assertEqual(r_gen[0], -2.0)

    def test_schema_multi_pun_and_controllable(self) -> None:
        single = SinglePunDetection(is_pun=True, pun_phrase="蛋定", original_phrase="淡定", phonetic_match="dan ding", explanation="同音")
        multi = MultiPunDetection.from_single(single)
        parsed = MultiPunDetection.from_json(multi.to_json())
        self.assertTrue(parsed.is_pun)
        self.assertEqual(len(parsed.puns), 1)

        req = ControllableGenRequest(topic="珍奶", style="廣告標語", dialect="國語", max_chars=30)
        self.assertIn("30 字內", req.to_user_prompt())


class TestPipelinesAndConfigs(unittest.TestCase):
    def test_all_yaml_configs_valid(self) -> None:
        cfg_dir = ROOT / "configs"
        files = sorted(cfg_dir.glob("*.yaml"))
        self.assertGreaterEqual(len(files), 5)
        for p in files:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            self.assertIn("stage", data)
            self.assertIn("model", data)
            self.assertIn("training", data)

    def test_dpo_pair_builder(self) -> None:
        pairs = build_pairs_from_metadata(ROOT / "data" / "metadata_schema.example.jsonl", min_score_gap=5.0)
        self.assertEqual(len(pairs), 1)
        self.assertGreater(pairs[0]["meta"]["chosen_score"], pairs[0]["meta"]["rejected_score"])

    def test_ingest_batches_temp(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            base = td / "base.jsonl"
            batch = td / "batch_01.jsonl"
            sample_pos = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "偵測這句話有沒有諧音梗：我開了一間早餐店叫蛋定人生。"},
                    {"role": "assistant", "content": json.dumps({
                        "is_pun": True, "pun_phrase": "蛋定人生", "original_phrase": "淡定人生",
                        "phonetic_match": "蛋定人生(dan ding ren sheng) ≈ 淡定人生(dan ding ren sheng)",
                        "explanation": "蛋與淡同音。"
                    }, ensure_ascii=False)},
                ]
            }
            sample_neg = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "偵測這句話有沒有諧音梗：明天開會的 deadline 改到週五下午三點，請大家提早 sync 進度。"},
                    {"role": "assistant", "content": json.dumps({
                        "is_pun": False, "pun_phrase": "", "original_phrase": "", "phonetic_match": "",
                        "explanation": "一般職場通知句，描述會議與截止時間。"
                    }, ensure_ascii=False)},
                ]
            }
            sample_gen = {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "用「超商咖啡」為主題生成一個諧音梗。"},
                    {"role": "assistant", "content": "讀音拆解：沒事(mei shi) -> 同音／近音替換詞：美式(mei shi)\n笑話：上班壓力太大就點一杯大冰美，喝完告訴自己一切都會美式。"},
                ]
            }
            base.write_text(json.dumps(sample_pos, ensure_ascii=False) + "\n", encoding="utf-8")
            batch.write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in [sample_pos, sample_neg, sample_gen]) + "\n",
                encoding="utf-8",
            )
            rep = ingest(
                base_dataset=base,
                incoming_files=[batch],
                output_dataset=td / "out.jsonl",
                train_out=td / "train.jsonl",
                val_out=td / "val.jsonl",
                lexicon_out=td / "lex.json",
                grpo_out=td / "grpo.jsonl",
                drop_unverified_gen=True,
            )
            self.assertEqual(rep["output_total"], 3)
            self.assertEqual(rep["stats"].get("dropped_duplicate_user"), 1)
            self.assertGreater(rep["grpo_prompts_exported"], 0)

    def test_gen_self_identical_and_neg_balancer(self) -> None:
        from scripts.clean_dataset import _is_gen_self_identical, stratified_downsample_neg
        import random

        self.assertTrue(_is_gen_self_identical("讀音拆解：婚約(hun-iok) -> 同音／近音替換詞：婚約(hun-iok)"))
        self.assertFalse(_is_gen_self_identical("讀音拆解：嚴肅(yan su) -> 同音／近音替換詞：鹽酥(yan su)"))

        neg_rows = []
        for i in range(40):
            body = f"今天開會討論 API 規格第 {i} 版。" if i < 10 else (
                f"伊昨昏轉來厝裡食飯第 {i} 次。" if i < 20 else f"這是一段超過三十五個字的台灣地方景點介紹與日常敘述句子用來測試長句抽樣編號第{i}筆。"
            )
            neg_rows.append({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"偵測這句話有沒有諧音梗：{body}"}, {"role": "assistant", "content": "{}"}]})
        selected, buckets = stratified_downsample_neg(neg_rows, target_n=20, rng=random.Random(42))
        self.assertEqual(len(selected), 20)
        self.assertGreater(buckets.get("en_mixed", 0), 0)
        self.assertGreater(buckets.get("taiwanese", 0), 0)

    def test_golden_test_integrity_and_modelfile(self) -> None:
        from scripts.benchmark_golden import score_golden_results
        from scripts.export_gguf import write_modelfile

        golden_path = ROOT / "data" / "golden_test.jsonl"
        self.assertTrue(golden_path.exists())
        with golden_path.open("r", encoding="utf-8") as gf:
            rows = [json.loads(l) for l in gf if l.strip()]
        self.assertEqual(len(rows), 200)

        preds = {
            r["id"]: (json.dumps(r["gold"], ensure_ascii=False) if r["task_type"] != "generate" else r["gold_reference"])
            for r in rows
        }
        rep = score_golden_results(rows, preds)
        self.assertEqual(rep["detection_overall"]["f1"], 1.0)
        self.assertEqual(rep["generation_overall"]["format_valid_rate"], 1.0)

        with tempfile.TemporaryDirectory() as td:
            mf = write_modelfile(Path(td), "tw-pun-q4_k_m.gguf")
            content = mf.read_text(encoding="utf-8")
            self.assertIn("FROM ./tw-pun-q4_k_m.gguf", content)
            self.assertIn("繁體中文諧音梗專家", content)

    def test_three_line_comedy_cot(self) -> None:
        from scripts.clean_dataset import normalize_generate
        from src.phonetics.verifier import verify_generation_output

        comedy = (
            "諧音核心：擺久蛤蜊(bai jiu ge li) -> 白酒蛤蜊(bai jiu ge li)\n"
            "鋪陳設計：以海鮮保存問題製造預期，再用料理名稱諧音反轉\n"
            "笑話：蛤蜊放很久會變成什麼？白酒蛤蜊。"
        )
        ev = verify_generation_output(comedy)
        self.assertTrue(ev["format_valid"])
        self.assertTrue(ev["phonetic_valid"])
        self.assertEqual(format_reward_fn([comedy], task_type=["generate"]), [1.0])
        self.assertEqual(non_leak_reward_fn([comedy], task_type=["generate"]), [0.5])

        res = normalize_generate("用「蛤蜊」為主題生成一個諧音梗。", comedy)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertIn("鋪陳設計：", res[1])
        self.assertIn("笑話：蛤蜊放很久", res[1])


if __name__ == "__main__":
    unittest.main()
