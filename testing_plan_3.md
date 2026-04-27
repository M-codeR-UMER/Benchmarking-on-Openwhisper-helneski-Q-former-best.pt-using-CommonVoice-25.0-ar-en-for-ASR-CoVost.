Ensure E2E Pipeline REALLY Uses ASR Output

This is now the most important remaining validation.

Verify:

Speech
→ Whisper ASR transcript
→ MT

NOT:

Ground truth transcript accidentally reused

This kind of leakage bug is VERY common.

after above work :-
add  testing_plan changes to readme.md 
and also show some of the pipeline json result there.