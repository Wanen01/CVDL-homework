import struct, numpy as np, os, pickle, cv2, glob, random

def iter_gnt_file(path):
    with open(path, 'rb') as f:
        while True:
            header = f.read(10)
            if len(header) < 10:
                break
            tagcode = (header[4] << 8) | header[5]
            width = int.from_bytes(header[6:8], 'little')
            height = int.from_bytes(header[8:10], 'little')
            img_bytes = f.read(width * height)
            if len(img_bytes) < width * height:
                break
            img = np.frombuffer(img_bytes, dtype=np.uint8).reshape(height, width)
            try:
                ch = struct.pack('>H', tagcode).decode('gb2312')
            except Exception:
                continue
            if len(ch) != 1:
                continue
            yield img, ch

def collect(gnt_files, keep_chars=None, max_per_class=60):
    samples = []
    count = {}
    for fp in gnt_files:
        for img, ch in iter_gnt_file(fp):
            if keep_chars is not None and ch not in keep_chars:
                continue
            if count.get(ch, 0) >= max_per_class:
                continue
            samples.append((img, ch))
            count[ch] = count.get(ch, 0) + 1
    return samples

if __name__ == '__main__':
    raw_dir = '/data/user23300128/shijue/data/raw'
    train_files = [f for f in glob.glob(os.path.join(raw_dir, '*.gnt'))
                   if int(os.path.basename(f).split('-')[0]) < 1200]
    test_files = [f for f in glob.glob(os.path.join(raw_dir, '*.gnt'))
                  if int(os.path.basename(f).split('-')[0]) >= 1200]

    # 先用 500 常用字限规模；想大一点改 1000
    common = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严龙飞"
    keep = set(common)

    train_samples = collect(train_files, keep_chars=keep, max_per_class=80)
    test_samples = collect(test_files, keep_chars=keep, max_per_class=30)

    print('train:', len(train_samples), 'classes:', len(set(c for _, c in train_samples)))
    print('test:', len(test_samples), 'classes:', len(set(c for _, c in test_samples)))

    out_dir = '/data/user23300128/shijue/data'
    with open(os.path.join(out_dir, 'train_subset.pkl'), 'wb') as f:
        pickle.dump(train_samples, f)
    with open(os.path.join(out_dir, 'test_subset.pkl'), 'wb') as f:
        pickle.dump(test_samples, f)

    prev = os.path.join(out_dir, 'preview')
    os.makedirs(prev, exist_ok=True)
    for i, (img, ch) in enumerate(train_samples[:20]):
        cv2.imwrite(os.path.join(prev, f'{i}_{ch}.png'), 255 - img)
    print('saved')