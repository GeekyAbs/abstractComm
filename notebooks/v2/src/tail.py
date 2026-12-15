# %% [markdown]
# ## Optional: push the checkpoint to the HF Hub
# Needs an `HF_TOKEN` Kaggle secret with write access. The repo is created **private**.
# The other way to hand off is Kaggle's *Add Input → Notebook Output* in the next notebook; `resolve_ckpt` finds it automatically.

# %%
HF_REPO = None   # e.g. "your-username/abscomm-" + PHASE
if HF_REPO:
    from huggingface_hub import HfApi, login
    from kaggle_secrets import UserSecretsClient
    login(UserSecretsClient().get_secret("HF_TOKEN"))
    HfApi().create_repo(HF_REPO, private=True, exist_ok=True)
    HfApi().upload_folder(folder_path=CKPT_OUT, repo_id=HF_REPO)
    print("pushed to", HF_REPO)
