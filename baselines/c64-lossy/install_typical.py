from pathlib import Path

workspace = Path('/root/autodl-tmp/slime-work')
speculative = Path('/opt/slime-image/env-cu130/lib/python3.12/site-packages/sglang/srt/speculative')
verifier = speculative / 'eagle_utils.py'
evaluation = workspace / 'hardware-aware/eval_full.py'

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'Expected exactly one match for {old!r}')
    return source.replace(old, new, 1)

source = verifier.read_text()
source = replace_once(source, 'import math\n', 'import math\nimport os\n')
anchor = 'def _verify_uses_greedy('
helper = '''# Set before spawning the engine workers by the opt-in evaluation entrypoint.
_TYPICAL_ACCEPTANCE = os.environ.get("EAGLE3_TYPICAL_ACCEPTANCE") == "1"
_TYPICAL_POSTERIOR_THRESHOLD = 0.09
_TYPICAL_POSTERIOR_ALPHA = 0.3


def _typical_greedy_predictions(logits, candidates, next_child):
    """Select eligible draft children and use target argmax for corrections."""
    width = candidates.shape[1]
    greedy = logits.argmax(dim=-1).reshape_as(candidates)
    if width == 1:
        return greedy

    # With EAGLE top-k=1 each parent has at most one child. Child pointers
    # address positions within the same request; -1 means there is no child.
    child_token = candidates.gather(1, next_child.clamp_min(0).long()).long()
    log_probs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    child_log_prob = log_probs.gather(1, child_token.reshape(-1, 1)).reshape_as(greedy)
    # Mask padded/forbidden logits for the 0 * log(0) term.
    entropy = -(log_probs.exp() * log_probs.nan_to_num(neginf=0.0)).sum(dim=-1)
    log_threshold = (math.log(_TYPICAL_POSTERIOR_ALPHA) - entropy).clamp(
        max=math.log(_TYPICAL_POSTERIOR_THRESHOLD)
    )
    eligible = (next_child >= 0) & (child_log_prob > log_threshold.reshape_as(greedy))
    return torch.where(eligible, child_token, greedy)


'''
source = replace_once(source, anchor, helper + anchor)
old = '''        target_predict = torch.argmax(next_token_logits, dim=-1)
        target_predict = target_predict.reshape(bs, verify_input.draft_token_num)
        predict, accept_index, num_correct_drafts = verify_tree_greedy_func('''
new = '''        if _TYPICAL_ACCEPTANCE:
            if not sampling_info.is_all_greedy or verify_input.tree_topk != 1:
                raise RuntimeError("Typical EAGLE3 evaluation requires greedy requests and top-k=1")
            target_predict = _typical_greedy_predictions(
                next_token_logits, candidates, verify_input.retrieve_next_token
            )
        else:
            target_predict = torch.argmax(next_token_logits, dim=-1).reshape_as(candidates)
        predict, accept_index, num_correct_drafts = verify_tree_greedy_func('''
source = replace_once(source, old, new)
bench = evaluation.read_text()
bench = replace_once(bench, 'full-c96-continuous', 'full-c64-continuous-t0-typical')
bench = replace_once(bench, 'CONCURRENCY = 96', 'CONCURRENCY = 64')
bench = replace_once(bench, 'temperature=1,top_p=1', 'temperature=0,top_p=1,acceptance="typical",posterior_threshold=0.09,posterior_alpha=0.3')
bench = replace_once(bench, 'temperature=1.,top_p=1.', 'temperature=0.,top_p=1.')
bench = replace_once(bench, ' engine=sgl.Engine(**kw)', ' engine=sgl.Engine(**kw)')
# The launcher exports the opt-in flag before any SGLang modules are imported.
launcher = workspace / 'hardware-aware/run-full.sh'
launch = replace_once(launcher.read_text(), 'exec python hardware-aware/eval_full.py', 'export EAGLE3_TYPICAL_ACCEPTANCE=1\nexec python hardware-aware/eval_full.py')

for path, contents in ((verifier, source), (evaluation, bench)):
    compile(contents, str(path), 'exec')
for path, contents in ((verifier, source), (evaluation, bench), (launcher, launch)):
    pending = path.with_suffix('.typical.tmp')
    pending.write_text(contents)
    pending.chmod(path.stat().st_mode & 0o777)
    pending.replace(path)
print('Installed opt-in typical acceptance, concurrency=64, temperature=0')
