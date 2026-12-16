import hashlib


def partition_digest(anchors):
    fingerprint = hashlib.sha256()
    for anchor in anchors:
        partition = anchor.unmerge.detach().cpu().contiguous().numpy()
        fingerprint.update(str(partition.shape).encode())
        fingerprint.update(partition.tobytes())
    return fingerprint.hexdigest()


def partition_memberships(anchors):
    """List the source channel groups at each interface, independent of output order."""
    return [sorted(mapping.unmerge[:, col].nonzero().flatten().tolist()
                   for col in range(mapping.unmerge.shape[1]))
            for mapping in anchors]
