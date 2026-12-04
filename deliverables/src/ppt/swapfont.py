"""Copy a deck with one font name replaced, for a LibreOffice render that has no Malgun Gothic.
AppleGothic has the same Hangul advance (1.0 em) as Malgun Gothic and slightly wider Latin, so
the copy is a conservative stand-in for text width. Line heights are fixed with exact spacing."""
import sys, zipfile
src, dst, old, new = sys.argv[1:5]
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename.endswith(".xml"):
            data = data.replace(old.encode(), new.encode())
        zout.writestr(item, data)
