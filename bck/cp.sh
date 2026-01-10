SRC="$HOME/AVMS/src/main/webapp/resources"
DEST="/home/jenkins/bck"

mkdir -p "$DEST/idproof-front-back" "$DEST/idproof-back-back" "$DEST/profiles-back"

find "$SRC/idproof-front" -maxdepth 1 -type f | shuf -n 100 | while read -r file; do
    cp "$file" "$DEST/idproof-front-back/"
done

find "$SRC/idproof-back" -maxdepth 1 -type f | shuf -n 100 | while read -r file; do
    cp "$file" "$DEST/idproof-back-back/"
done

find "$SRC/profiles" -maxdepth 1 -type f | shuf -n 100 | while read -r file; do
    cp "$file" "$DEST/profiles-back/"
done

