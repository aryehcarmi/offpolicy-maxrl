from operations import export, launch, rows

def lane(seed):
    return "acarmi" if seed in (101,102,105) else "aryehcarmi"

if __name__=="__main__":
    # Interleave seeds across workspaces; let one seed per lane complete as soon as slots open.
    for seed in (101,103,102,104,105):
        for row in rows:
            if row["action"]=="generate" and row["seed"]==seed:
                launch(row,lane(seed),5100)
        if seed==101:
            parity=next(r for r in rows if r["action"]=="parity")
            launch(parity,"acarmi",2400)
    export()

