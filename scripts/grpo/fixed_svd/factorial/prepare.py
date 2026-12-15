from pathlib import Path


def patch(path, changes):
    p = Path(path)
    text = p.read_text()
    for a,b in changes:
        assert text.count(a)==1,a
        text=text.replace(a,b)
    p.write_text(text)


patch('src/grpo/grpo.py', [
    ('''        if native_moving_svd:
            from fixed_svd import install
            install(model, BitLinear, os.environ["FIXED_SVD_RECIPE"], os.environ["FIXED_SVD_PROFILE"])''',
     '''        from fixed_svd import install
        assert native_mode in ("direct","moving_mean_64_w_svd")
        arm = os.environ["ABLATION_ARM"]
        assert arm in ("A","B","C","D") and native_moving_svd == (arm in "CD")
        width = "all" if arm in "BD" else 0
        install(model, BitLinear, "meanall" if width else "amax",
                os.environ["ACTIVE_PROFILE"], width=width, svd=native_moving_svd)'''),
    ('set_mean_phase=set_mean_phase if native_moving_width else None,','set_mean_phase=set_mean_phase,'),
    ('    trainer.train(resume_from_checkpoint=resume_checkpoint)',
     '''    from observe import ActivationRecorder
    trainer.add_callback(ActivationRecorder(trainer))
    trainer.train(resume_from_checkpoint=resume_checkpoint)''')])
patch('scripts/grpo/run_native_small_fast.sh',[
    ('GRPO_TIM_STEPS=200,250,300,350,400,449','GRPO_TIM_STEPS=0,1,2,49,99,149,199,249,299,349,399,449')])
