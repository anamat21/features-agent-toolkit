import os
from git import Repo

current_repo = 0
current_swe_exp = -2

repo_paths = ["langchain_repo", "pickledb_repo", "sphinx_repo", "astropy_repo", "django_repo", "sqlfluff_repo", "pvlib_repo"]
additional_paths = ["/libs/langchain/langchain/", "", "/sphinx/", "/astropy/", "/django/", "/src/sqlfluff/", "/pvlib/"]
repo_urls = ["https://github.com/langchain-ai/langchain", "https://github.com/patx/pickledb", "https://github.com/sphinx-doc/sphinx", "https://github.com/astropy/astropy", "https://github.com/django/django", "https://github.com/sqlfluff/sqlfluff", "https://github.com/pvlib/pvlib-python"]
commit_hashes = ["7bdc11e87c7d86dcc2a087eccb7a7c129a473415", "a5917978be39d13cd90b517e1de4e7a539ffaa48", "580e644f24f1c5ae5b94784fb73a9953a178fd26", "a820c139ccbe6d1865d73c4a459945cd69899f8f", "e326fa53038f616d949e4f981dab6187d2ca9470", "30c62e368529df01faa609d6b38456a7b0db9b53"]

# Clone
repo_path = repo_paths[current_repo]

if not os.path.exists(repo_path):
    repo = Repo.clone_from(repo_urls[current_repo], to_path=repo_path)
else:
    print(f"The directory '{repo_path}' already exists. Skipping cloning.")
    repo = Repo(repo_path)

repo_path += additional_paths[current_repo]

fifty_first_commits = list(repo.iter_commits("master"))[-50:]
assert len(fifty_first_commits) == 50

for i, commit in enumerate(fifty_first_commits):
    print ("commit # "+ str(i+1))
    tree = commit.tree

    print(len(list(tree.traverse())))

    for blob in list(tree.traverse()):
        print(blob.name)

    break




