import hashlib


def partition_digest(anchors):
    fingerprint = hashlib.sha256()
    for anchor in anchors:
        partition = anchor.unmerge.detach().cpu().contiguous().numpy()
        fingerprint.update(str(partition.shape).encode())
        fingerprint.update(partition.tobytes())
    return fingerprint.hexdigest()
