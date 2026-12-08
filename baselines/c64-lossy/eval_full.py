import asyncio
import os,json,time,re,importlib.util
from pathlib import Path
import sglang as sgl
from transformers import AutoTokenizer
ROOT=Path('/root/autodl-tmp/slime-work'); OUT=ROOT/'runs/hardware-aware-gpu-load-full-c64-continuous-t0-typical-rerun-20261208-125516'
CONCURRENCY = 64
OUT.mkdir(exist_ok=True)
def main():
 spec=importlib.util.spec_from_file_location('spider_eval',ROOT/'sql-agent-eagle3-prep/sql-baseline/examples/sql_agent/spider.py'); db=importlib.util.module_from_spec(spec); spec.loader.exec_module(db)
 model=str(ROOT/'models/Qwen3-4B-Instruct-2507'); draft=str(ROOT/'sql-agent-eagle3-prep/runs/eagle3-sql-20261207-135930/epoch_2_step_10771')
 rows=[json.loads(x) for x in open(ROOT/'sql-agent-eagle3-prep/runs/hour-20261207-133626/original-eval/dev.jsonl')]
 tok=AutoTokenizer.from_pretrained(model)
 kw=dict(model_path=model,context_length=4096,mem_fraction_static=.6,max_running_requests=CONCURRENCY,disable_cuda_graph=True,attention_backend='flashinfer',random_seed=42,log_level='warning',speculative_algorithm='EAGLE3',speculative_draft_model_path=draft,speculative_num_steps=3,speculative_eagle_topk=1,speculative_num_draft_tokens=4,speculative_adaptive=True,speculative_adaptive_config='/root/autodl-tmp/slime-work/hardware-aware/a800-gpu-load.json')
 json.dump(dict(engine=kw,temperature=0,top_p=1,acceptance="typical",posterior_threshold=0.09,posterior_alpha=0.3,max_new_tokens=256,max_turns=4,count=len(rows),submission_mode="continuous", trajectory_workers=CONCURRENCY+16),open(OUT/'config.json','w'),indent=2)
 engine=sgl.Engine(**kw)
 params=dict(temperature=0.,top_p=1.,max_new_tokens=256)
 engine.generate([tok.apply_chat_template(rows[0]['messages'],tokenize=False,add_generation_prompt=True)],params); engine.flush_cache()
 try:
    engine.loop.run_until_complete(evaluate(engine, tok, db, rows, params))
 finally:
    engine.shutdown()
 print('DONE', flush=True)


async def evaluate(engine, tok, db, rows, params):
    print('EVAL_STARTED', len(rows), flush=True)
    start = time.perf_counter()
    slots = asyncio.Semaphore(CONCURRENCY)
    tools = asyncio.Semaphore(8)
    pending = iter(enumerate(rows))
    totals = dict(correct=0, completed=0, tokens=0, accepted=0, verify=0)
    inflight = 0
    peak_inflight = 0
    last_change = start
    busy_seconds = 0.0
    request_seconds = 0.0

    def change_inflight(delta):
        nonlocal inflight, peak_inflight, last_change, busy_seconds, request_seconds
        now = time.perf_counter()
        interval = now - last_change
        if inflight:
            busy_seconds += interval
            request_seconds += interval * inflight
        inflight += delta
        peak_inflight = max(peak_inflight, inflight)
        last_change = now

    def execute_action(row, kind, query):
        database = row['metadata']['database']
        result = db.execute(database, query.strip())
        if kind.lower() == 'final':
            gold = db.execute(database, row['gold_sql'])
            return '', True, db.matches(result, gold, row['gold_sql'])
        observation = json.dumps(result[:8], default=str, ensure_ascii=False)
        return observation.encode('utf-8', errors='backslashreplace').decode()[:2048], False, False

    async def run_question(index, row):
        prompt = tok.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True)
        input_ids = tok.encode(prompt, add_special_tokens=False)
        item = dict(index=index, db_id=row['metadata']['db_id'], gold=row['gold_sql'],
                    correct=False, submitted=False, turns=[])
        for _ in range(4):
            remaining = 4096 - len(input_ids)
            if remaining <= 0:
                break
            async with slots:
                change_inflight(1)
                try:
                    response = await engine.async_generate(
                        input_ids=input_ids,
                        sampling_params=dict(params, max_new_tokens=min(256, remaining)),
                    )
                finally:
                    change_inflight(-1)
            meta = response['meta_info']
            text = response['text'].strip()
            totals['tokens'] += meta['completion_tokens']
            totals['accepted'] += meta.get('spec_num_correct_drafts', 0)
            totals['verify'] += meta.get('spec_verify_ct', 0)
            action = re.fullmatch(r'<(query|final)>(.*?)</\1>', text, re.S | re.I)
            observation = 'Return one <query>SQL</query> or <final>SQL</final> action.'
            error = None
            if action:
                try:
                    async with tools:
                        observation, item['submitted'], item['correct'] = await asyncio.to_thread(
                            execute_action, row, action[1], action[2]
                        )
                except Exception as exc:
                    error = str(exc)
                    observation = ('SQL error: ' + error)[:512]
            item['turns'].append(dict(text=text, meta=meta, error=error))
            if item['submitted']:
                break
            observation = observation.replace('<|', '< |').replace('</tool_response>', '')
            continuation = (
                response['text'] + '<|im_end|>\n<|im_start|>user\n<tool_response>\n'
                + observation + '\n</tool_response><|im_end|>\n<|im_start|>assistant\n'
            )
            input_ids += tok.encode(continuation, add_special_tokens=False)
        return item

    def summarize():
        elapsed = time.perf_counter() - start
        return dict(
            totals, elapsed_seconds=elapsed, generation_busy_seconds=busy_seconds,
            accuracy=totals['correct'] / totals['completed'],
            tokens_per_second=totals['tokens'] / elapsed,
            questions_per_second=totals['completed'] / elapsed,
            generation_peak_inflight=peak_inflight,
            generation_mean_inflight=request_seconds / elapsed,
        )

    with (OUT / 'samples.jsonl').open('w') as samples:
        async def worker():
            for index, row in pending:
                item = await run_question(index, row)
                samples.write(json.dumps(item, ensure_ascii=False) + '\n')
                totals['correct'] += int(item['correct'])
                totals['completed'] += 1
                if totals['completed'] % CONCURRENCY == 0:
                    samples.flush()
                    summary = summarize()
                    (OUT / 'progress.json').write_text(json.dumps(summary, indent=2))
                    print('PROGRESS', json.dumps(summary), flush=True)

        async with asyncio.TaskGroup() as group:
            for _ in range(min(len(rows), CONCURRENCY + 16)):
                group.create_task(worker())
    summary = summarize()
    for name in ('progress.json', 'summary.json'):
        (OUT / name).write_text(json.dumps(summary, indent=2))
    print('PROGRESS', json.dumps(summary), flush=True)


if __name__=='__main__': main()
