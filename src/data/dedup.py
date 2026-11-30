def normalized(text):
    return " ".join(text.lower().split())


def drop_test_duplicates(splits):
    texts = {normalized(record.claim) for record in splits["test"]}
    videos = {path.name for record in splits["test"] for path in record.videos}

    def keep(record):
        return normalized(record.claim) not in texts and not any(path.name in videos for path in record.videos)

    return {name: records if name == "test" else [record for record in records if keep(record)]
            for name, records in splits.items()}
