import sys
sys.path.append('..')


from neo4j import GraphDatabase
from collections import defaultdict
from data.rippleeffect_rels import Relation
import json
from tqdm import tqdm
import time
class MineDriver:

    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()


if __name__ == "__main__":
    
    MQUAKE_RELATION_SET = {'P40', 'P276', 'P17', 'P169', 'P1037', 'P449', 'P1412', 'P37', 'P69', 'P488', 'P175', 'P35', 'P30', 'P136', 'P112', 'P159', 'P50', 'P19', 'P740', 
    'P190', 'P27', 'P20', 'P286', 'P1308', 'P170', 'P800', 'P413', 'P106', 'P364', 'P178', 'P26', 'P463', 'P176', 'P131', 'P495', 'P264', 'P6', 'P36', 
    'P140', 'P407', 'P108', 'P937', 'P641', 'P127'}

    RIPPLEEFFECT_RELATION_SET = {'P1340', 'P20', 'P43', 'P569', 'P1376', 'P36', 'P155', 'P101', 'P26', 'P108', 'P27', 'P140', 'P86', 'P84', 'P7', 'P119', 'P35', 'P57',
    'P1971', 'P39', 'P85', 'P9', 'P21', 'P91', 'P172', 'P69', 'P570', 'P112', 'P25', 'P37', 'P3373', 'P30', 'P103', 'P106', 'P54',
    'P161', 'P44', 'P98', 'P22', 'P166', 'P6', 'P58', 'P40', 'P17', 'P38', 'P50', 'P118', 'P156', 'P19'}
    PATH_EVALUATION = True
    REVERSE_RELATION_MINE = False
    TWO_HOP_CHECK = True
    THREE_HOP_CHECK = True
    # greeter = HelloWorldExample("bolt://localhost:7474", "neo4j", "password")
    greeter = MineDriver("bolt://localhost:7687", "neo4j", "password")
    driver = greeter.driver

    


    
    all_possible_relations = ["P1344", "P31", "P910", "P421", "P17", "P1056", "P54", "P161", "P101", "P27", "P5769", "P1889", "P131", "P279", "P47", "P1435", "P1151", "P1313", "P2578", "P166", "P61", "P138", "P735", "P937", "P1343", "P21", "P641", "P155", "P750", "P527", "P7867", "P150", "P1546", "P1366", "P4312", "P156", "P413", "P19", "P190", "P102", "P57", "P65", "P58", "P1533", "P36", "P136", "P119", "P5125", "P411", "P840", "P282", "P1811", "P196", "P127", "P734", "P106", "P1465", "P463", "P1532", "P137", "P397", "P1881", "P5323", "P495", "P39", "P38", "P364", "P4552", "P793", "P1424", "P69", "P108", "P1792", "P1399", "P20", "P118", "P6259", "P361", "P4969", "P105", "P462", "P802", "P2852", "P1981", "P171", "P2670", "P1431", "P4000", "P22", "P1412", "P241", "P8933", "P206", "P410", "P3373", "P800", "P141", "P427", "P86", "P2853", "P140", "P2633", "P344", "P512", "P2283", "P6104", "P551", "P25", "P1196", "P5008", "P8989", "P607", "P509", "P9714", "P708", "P6379", "P1557", "P360", "P437", "P417", "P460", "P122", "P5021", "P1552", "P7763", "P1411", "P1066", "P1346", "P172", "P40", "P197", "P1427", "P185", "P26", "P2079", "P3095", "P103", "P7959", "P530", "P1416", "P11146", "P366", "P1455", "P1444", "P1923", "P81", "P3494", "P2416", "P50", "P407", "P4320", "P1754", "P1365", "P403", "P6886", "P805", "P2962", "P1906", "P1303", "P7938", "P194", "P2184", "P111", "P115", "P16", "P609", "P1001", "P4322", "P135", "P6885", "P4323", "P2094", "P1454", "P286", "P1376", "P144", "P184", "P37", "P2596", "P1464", "P30", "P53", "P162", "P176", "P159", "P611", "P276", "P3497", "P4321", "P2321", "P3179", "P7937", "P201", "P741", "P3912", "P6112", "P1716", "P272", "P1830", "P237", "P180", "P915", "P35", "P97", "P1884", "P6", "P516", "P859", "P112", "P3643", "P674", "P291", "P4002", "P4202", "P264", "P921", "P828", "P10611", "P552", "P1791", "P175", "P9493", "P289", "P1040", "P170", "P2747", "P8596", "P5841", "P1995", "P1420", "P6275", "P664", "P205", "P814", "P179", "P263", "P5607", "P452", "P485", "P3450", "P1456", "P87", "P7561", "P5658", "P2554", "P2758", "P195", "P974", "P2061", "P2408", "P3173", "P1740", "P749", "P610", "P4908", "P795", "P358", "P740", "P208", "P2238", "P149", "P186", "P4647", "P1269", "P5970", "P2632", "P702", "P2789", "P747", "P178", "P85", "P7888", "P8138", "P2388", "P4614", "P469", "P725", "P126", "P885", "P3610", "P10527", "P2348", "P209", "P400", "P6216", "P682", "P1038", "P461", "P78", "P1192", "P355", "P3096", "P449", "P1622", "P5817", "P423", "P6087", "P681", "P658", "P680", "P647", "P3300", "P84", "P1589", "P1434", "P163", "P3075", "P92", "P631", "P841", "P736", "P1950", "P703", "P669", "P676", "P710", "P1879", "P2564", "P1142", "P91", "P483", "P88", "P1304", "P2936", "P8345", "P466", "P8402", "P8744", "P1382", "P3018", "P598", "P945", "P5096", "P825", "P6758", "P8453", "P200", "P66", "P1403", "P1347", "P98", "P566", "P2515", "P3342", "P1433", "P2541", "P9241", "P7603", "P767", "P559", "P7084", "P832", "P412", "P7779", "P706", "P3876", "P10290", "P4195", "P5278", "P10280", "P451", "P2868", "P189", "P8411", "P1071", "P3730", "P579", "P556", "P7153", "P1876", "P8625", "P522", "P183", "P404", "P123", "P5816", "P1029", "P2175", "P301", "P1321", "P3091", "P837", "P797", "P1050", "P3489", "P488", "P1158", "P8324", "P375", "P3712", "P812", "P3320", "P3780", "P3602", "P1441", "P2817", "P1299", "P12081", "P8032", "P3501", "P737", "P193", "P121", "P4794", "P3716", "P1535", "P3493", "P3364", "P7047", "P2579", "P511", "P1035", "P765", "P1340", "P1598", "P9566", "P1327", "P3261", "P2289", "P1080", "P275", "P1853", "P6364", "P3262", "P5026", "P5800", "P113", "P1877", "P177", "P287", "P770", "P1389", "P3966", "P5056", "P2359", "P7078", "P5025", "P942", "P3403", "P941", "P553", "P1891", "P306", "P8047", "P2522", "P3701", "P10254", "P4185", "P6872", "P1200", "P8371", "P2702", "P8500", "P3156", "P408", "P2354", "P5138", "P2293", "P4777", "P908", "P1387", "P914", "P852", "P1672", "P5869", "P853", "P2629", "P479", "P5201", "P3828", "P12443", "P6365", "P8956", "P2500", "P169", "P59", "P5052", "P277", "P833", "P8289", "P4545", "P1419", "P5236", "P3189", "P2978", "P870", "P1542", "P1840", "P3092", "P1064", "P5009", "P3919", "P826", "P1026", "P3174", "P406", "P1809", "P930", "P2822", "P4733", "P6942", "P803", "P3279", "P2505", "P1034", "P2684", "P2738", "P629", "P2597", "P3216", "P8031", "P1037", "P1574", "P2358", "P618", "P2365", "P371", "P10672", "P4952", "P1032", "P2650", "P3335", "P3301", "P8225", "P4788", "P2499", "P3650", "P971", "P4149", "P2341", "P425", "P769", "P4330", "P972", "P634", "P8026", "P129", "P2012", "P739", "P720", "P7767", "P8431", "P2438", "P1283", "P10606", "P931", "P3448", "P1027", "P1268", "P1145", "P2159", "P10241", "P376", "P4608", "P6658", "P2643", "P608", "P10588", "P562", "P489", "P9600", "P414", "P447", "P3259", "P3438", "P8875", "P5028", "P2737", "P547", "P768", "P9215", "P1383", "P3402", "P4743", "P2935", "P398", "P2286", "P3022", "P2288", "P912", "P4843", "P8852", "P2095", "P9419", "P2813", "P5051", "P1657", "P3967", "P1478", "P4791", "P3834", "P2517", "P1652", "P520", "P1363", "P1885", "P9929", "P991", "P2975", "P110", "P541", "P726", "P7374", "P2673", "P1462", "P3032", "P7327", "P807", "P1875", "P10624", "P3205", "P1640", "P2846", "P2546", "P1576", "P3815", "P4584", "P3310", "P9071", "P2652", "P504", "P1165", "P3490", "P790", "P2976", "P2152", "P3306", "P8030", "P3491", "P2329", "P450", "P3931", "P4290", "P5522", "P1582", "P5475", "P3729", "P6803", "P834", "P3085", "P7782", "P7582", "P2756", "P2674", "P1308", "P1336", "P3858", "P1079", "P2575", "P2363", "P1201", "P1074", "P2360", "P2614", "P210", "P1002", "P2959", "P157", "P4913", "P1999", "P3137", "P8450", "P2992", "P2700", "P532", "P7936", "P2512", "P7075", "P1595", "P10449", "P881", "P3842", "P2848", "P1654", "P505", "P3975", "P7163", "P2462", "P3822", "P501", "P500", "P944", "P6569", "P4586", "P5353", "P624", "P457", "P418", "P1075", "P927", "P2746", "P3719", "P6855", "P7377", "P4624", "P3989", "P12020", "P1406", "P3592", "P5514", "P5606", "P3025", "P467", "P8693", "P780", "P690", "P2695", "P2389", "P694", "P9139", "P1990", "P4428", "P4132", "P2989", "P5109", "P2922", "P3648", "P822", "P11108", "P783", "P788", "P612", "P5386", "P8786", "P3823", "P2568", "P785", "P1479", "P518", "P4353", "P784", "P636", "P6186", "P5004", "P655", "P4424", "P786", "P2567", "P2881", "P2882", "P787", "P789", "P3938", "P6338", "P5389", "P1625", "P2925", "P2637", "P1049", "P1568", "P1571", "P1547", "P1290", "P12686", "P8127", "P1302", "P6118", "P2176", "P923", "P9798", "P1312", "P9681", "P8874", "P1322", "P2974", "P831", "P9888", "P2563", "P2291", "P8546", "P2827", "P9549", "P748", "P2033", "P2851", "P5307", "P4043", "P2872", "P2371", "P12439", "P542", "P8339", "P3764", "P8701", "P5053", "P470", "P6477", "P167", "P8464", "P11801", "P3094", "P8006", "P5940", "P533", "P868", "P880", "P8196", "P4988", "P5623", "P9683", "P642", "P3113", "P12687", "P6540", "P1414", "P248", "P1560", "P5023", "P4446", "P114", "P3437", "P1534", "P5460", "P6978", "P689", "P9813", "P1531", "P4792", "P1072", "P1073", "P5588", "P8670", "P1678", "P1611", "P1046", "P5832", "P7903", "P567", "P568", "P6587", "P1171", "P926", "P928", "P970", "P8111", "P3803", "P1000", "P8097", "P6106", "P5996", "P5110", "P3161", "P2784", "P459", "P5095", "P11279", "P3103", "P3969", "P2825", "P2587", "P3026", "P4151", "P5446", "P7479", "P924", "P5422", "P6568", "P1750", "P11415", "P1429", "P1789", "P2743", "P8901", "P10906", "P8839", "P9652", "P4675", "P2894", "P7501", "P823", "P6962", "P3374", "P6195", "P8646", "P2591", "P1731", "P4224", "P517", "P688", "P684", "P2548", "P1057", "P5572", "P1606", "P5132", "P399", "P10741", "P1878", "P4452", "P3349", "P7406", "P6718", "P199", "P5995", "P8001", "P9237", "P9192", "P9086", "P3015", "P943", "P2551", "P2366", "P12617", "P10476", "P1398", "P588", "P2058", "P4805", "P4147", "P913", "P12452", "P4345", "P2647", "P5642", "P10607", "P5150", "P2560", "P2739", "P2375", "P1408", "P5054", "P7309", "P9234", "P1028", "P11738", "P693", "P534", "P3190", "P1753", "P3818", "P5707", "P4934", "P6437", "P6531", "P6166", "P4600", "P6185", "P4387", "P1656", "P4622", "P1423", "P4220", "P4510", "P12002", "P1018", "P3871", "P9302", "P4329", "P1637", "P4661", "P2378", "P7253", "P7137", "P9660", "P6271", "P9969", "P9803", "P816", "P3833", "P4379", "P8193", "P3428", "P5998", "P9191", "P6439", "P2838", "P9235", "P1596", "P5826", "P4884", "P2869", "P4688", "P3679", "P1060", "P1605", "P5072", "P523", "P3512", "P3275", "P1591", "P1956", "P707", "P7573", "P2849", "P3093", "P7108", "P4082", "P8131", "P1924", "P2860", "P4628", "P4809", "P4810", "P2820", "P8702", "P2098", "P521", "P6902", "P2239", "P4100", "P3019", "P5249", "P4844", "P7252", "P1703", "P5126", "P1704", "P3461", "P2384", "P8115", "P12363", "P8571", "P5805", "P543", "P545", "P3150", "P415", "P4044", "P9597", "P11558", "P1887", "P4878", "P2361", "P6532", "P8329", "P9239", "P7228", "P2701", "P12011", "P8413", "P2396", "P1537", "P1536", "P8615", "P7508", "P9899", "P6889", "P1012", "P10408", "P9883", "P1011", "P8739", "P8738", "P4967", "P10960", "P3082", "P3263", "P967", "P1593", "P7861", "P12457", "P744", "P1604", "P10374", "P2417", "P6291", "P2770", "P12330", "P5304", "P2155", "P550", "P11491", "P3148", "P12766", "P1620", "P3440", "P1264", "P12328", "P3460", "P6153", "P1227", "P2675", "P1202", "P3033", "P8864", "P589", "P6533", "P6534", "P1903", "P4437", "P1068", "P1041", "P7376", "P7167", "P6193", "P524", "P1851", "P2634", "P468", "P4292", "P1817", "P4324", "P3037", "P7781", "P9028", "P9895", "P9866", "P916", "P7169", "P6149", "P4599", "P3081", "P9488", "P12571", "P7045", "P12763", "P1951", "P1013", "P2444", "P6948", "P1776", "P9059", "P5059", "P10594", "P12041", "P8865", "P751", "P1780", "P5196", "P7160", "P9831", "P2839", "P560", "P5135", "P565", "P5444", "P10654", "P7419", "P2318", "P514", "P3902", "P12765", "P3158", "P12693", "P12694", "P3080", "P2156", "P537", "P1558", "P1349", "P9897", "P6440", "P11220", "P3776", "P6452", "P1639", "P1318", "P1204", "P1880", "P4968", "P3771", "P878", "P11484", "P4426", "P5131", "P1594", "P4006", "P7469", "P1211", "P4900", "P1199", "P872", "P2453", "P8403", "P4444", "P2545", "P12616", "P8822", "P1078", "P7643", "P12764", "P538", "P5136", "P2937", "P4099", "P811", "P3680", "P3739", "P2679", "P3781", "P2715", "P453", "P8363", "P8927", "P4425", "P2414", "P2828", "P5237", "P5202", "P7514", "P6241", "P12714", "P11197", "P12105", "P5152", "P1393", "P7604", "P6237", "P1779", "P6116", "P9926", "P2210", "P5102", "P1898", "P1897", "P9745", "P2127", "P11387", "P8889", "P2831", "P6954", "P8791", "P5070", "P3195", "P8058", "P654", "P10888", "P10837", "P10836", "P10946", "P11799", "P1706", "P10019", "P6657", "P2821", "P7727", "P10308", "P10568", "P9901", "P2681", "P7984", "P6530", "P546", "P8258", "P10067", "P1425", "P9047", "P1592", "P10894", "P1777", "P2353", "P9700", "P6875", "P1445", "P5872", "P12050", "P8938", "P2308", "P7086", "P7095", "P2392", "P8745", "P8746", "P1137", "P4543", "P6840", "P2550", "P6977", "P3014", "P10788", "P5873", "P6606", "P1194", "P8626", "P8627", "P11964", "P10645", "P2501", "P2319", "P4770", "P1039", "P8307", "P8263", "P8480", "P2445", "P12650", "P9325", "P8570", "P10642", "P9344", "P3415", "P3005", "P10228", "P1310", "P12484", "P9072", "P3496", "P5166", "P12322", "P7500", "P8866", "P8308", "P7378", "P4032", "P4101", "P8810", "P2667", "P4271", "P531", "P2377", "P8194", "P4875", "P4873", "P2279", "P11590", "P3264", "P11747", "P11849", "P5133", "P9977", "P6086", "P9887", "P4915", "P6819", "P3831", "P1775", "P1437", "P8004", "P128", "P3433", "P5024", "P2553", "P1136", "P3985", "P1917", "P1210", "P7261", "P10129", "P11105", "P1660", "P1916", "P7719", "P12795", "P2376", "P1910", "P6099", "P6339", "P2682", "P1911", "P4070", "P2507", "P1912", "P10994", "P5824", "P4745", "P2379", "P756", "P12526", "P659", "P5203", "P2502", "P9972", "P5589", "P3359", "P3355", "P3354", "P3358", "P3356", "P3357", "P3578", "P10806", "P12516", "P3772", "P10664", "P4443", "P5439", "P7209", "P3294", "P4634", "P5804", "P4646", "P3432", "P2964", "P3027", "P3028", "P3777", "P8706", "P5328", "P5030", "P5134", "P5012", "P8872", "P1686", "P1774", "P9810", "P5880", "P11814", "P8005", "P6563", "P6224", "P2680", "P6524", "P6938", "P6939", "P8652", "P548", "P12095", "P10661", "P9161", "P3816", "P9793", "P8045", "P5277", "P5280", "P7174", "P1677", "P2352", "P9260", "P6426", "P8764", "P11922", "P2842", "P11633", "P3274", "P7482", "P8331", "P1372", "P1170", "P10612", "P5248", "P5042", "P10680", "P11603", "P5425", "P10754", "P6191", "P10602", "P2429", "P10893", "P12456", "P10695", "P8107", "P8203", "P143", "P7367", "P5206", "P5913", "P12323", "P2841", "P9030", "P1855", "P2302", "P11812", "P873", "P2577", "P11231", "P4774", "P1909", "P12830", "P5961", "P925", "P9611", "P3416", "P6022", "P10176", "P7010", "P3773", "P2443", "P1629", "P10729", "P3774", "P5317", "P6095", "P3323", "P660", "P4850", "P11424", "P1918", "P11851", "P6001", "P12504", "P8306", "P7122", "P12621", "P9353", "P6608", "P5564", "P5185", "P12006", "P3741", "P5314", "P405", "P4882", "P5881", "P10339", "P922", "P7442", "P4954", "P8536", "P11385", "P5438", "P697", "P1221", "P1915", "P5137", "P887", "P5967", "P12503", "P10150", "P11611", "P11821", "P10630", "P11106", "P369", "P11356", "P4241", "P6243", "P12324", "P2912", "P11811", "P12475", "P12505", "P2876", "P10604", "P8423", "P6684", "P7162", "P9073", "P6884", "P3447", "P2309", "P5753", "P8503", "P4649", "P9259", "P2668", "P11463", "P7152", "P12663", "P7600", "P7601", "P10601", "P5802", "P10927", "P2875", "P9664", "P8824", "P1033", "P7481", "P12168", "P9547", "P9758", "P1913", "P1642", "P5040", "P8228", "P7087", "P10229", "P10714", "P1914", "P8241", "P3464", "P12099", "P10809", "P1354", "P7904", "P12476", "P929", "P3452", "P2303", "P11260"
    ]
    # Some relationships have many connections and are very slow to process
    # P17, P27, P37 are slow but important - consider special handling
    filter_out_ls = ["P21"]
        
    # relation_to_mine = all_possible_relations
    relation_to_mine = []
    # rest_notcomputed = MQUAKE_RELATION_SET - RIPPLEEFFECT_RELATION_SET
    for rel in ["P17", "P27", "P37", "P19"]:
        # Relation contains relations in RIPPLEEFFECT
        if rel in all_possible_relations and rel not in filter_out_ls:
            # Some relations in RIPPLEEFFECT no longer exist in wikidata, so remove them
            relation_to_mine.append(rel)
    if REVERSE_RELATION_MINE:
        reverse_relation = defaultdict(lambda: defaultdict(int))
        reverse_relation_total = defaultdict(dict)
        # Find two-hop loops before three-hop edges
        # First check if reverse relation r1 exists, then check if r1's tail contains a
        # Calculate how many b's have r1 out of 1000 r's, and how many of those tails contain a 
        with driver.session(database="neo4j") as session:
            for pID in tqdm(relation_to_mine, desc="get reverse relations"):
                match_res = session.run(
                    f"""
                        MATCH (a:`Q-item`)-[r:{pID}]->(b:`Q-item`)
                        WITH a, r, b LIMIT 10000
                        MATCH (b)-[r1]->(a) RETURN type(r1) as r1
                    """
                )
                        
                
                for r1 in match_res.value():
                    reverse_relation[pID][r1] += 1
                vaild_relation = [rel for rel, relnum in reverse_relation[pID].items() if relnum > 100]

                for r1 in vaild_relation:
                    # Count of relations where a has pID relation and b has r1 relation
                    # Compare with the count where r1 and pID are inverse relations to calculate a ratio
                    # r1 and pID are not necessarily inverse relations, but higher ratio suggests they might be
                    # This assumes the same 10000 triples are used in both runs
                    # In 10000 triples where r=pID, count of triples where tail has r1 and r1 is inverse / count where tail has r1
                    # This gives the probability of getting reverse_triple when seeing rule_head
                    total_res = session.run(
                        f"""
                            MATCH (a:`Q-item`)-[r:{pID}]->(b:`Q-item`)
                            WITH a, r, b LIMIT 10000
                            WHERE EXISTS {{(b)-[r1:{r1}]->(c)}}
                            RETURN COUNT(*) as total_count
                        """
                    )
                    t = total_res.data()
                    
                    reverse_relation_total[pID][r1] = (reverse_relation[pID][r1], t[0]['total_count'])
        with open("reverse_relation_mining_result.json", "w") as fd:
            json.dump(reverse_relation_total, fd)
        reverse_relation_filtered = defaultdict(list)
        # For child's inverse relation, it could be father or mother
        # Some relations can form multiple loops, e.g., capital relation can form loops with "capital of" or "is territorial entity"
        for pID in reverse_relation_total.keys():
            for r1, (match_num, total_num) in reverse_relation_total[pID].items():
                if total_num > 1000 and match_num / total_num > 0.8:
                    reverse_relation_filtered[pID].append(r1)
                
        with open("reverse_relation_mining_filtered_result.json", "w") as fd:
            json.dump(reverse_relation_filtered, fd)
                
    else:
        with open("reverse_relation_mining_filtered_result.json", "r") as fd:
            reverse_relation_filtered = json.load(fd)
    print("reverse done")
    # wikidata_relationships = ["mother", "father", "spouse", "step mother", "step father", ]
    # mining_PIDs = ["P17", "P22", "P3373"]
    # print(relation_to_mine)
    if TWO_HOP_CHECK:
        with driver.session(database="neo4j") as session:
            relation_alter_path = defaultdict(lambda: defaultdict(int))
            relation_alter_path_ratio = defaultdict(lambda: defaultdict(int))   
            relation_alter_path_matches = defaultdict(lambda: defaultdict(int))   
            relation_alter_path_stats = defaultdict(lambda: defaultdict(dict))  
            for pID in relation_to_mine:
                start_time = time.time()
                twohop_rels = session.run(
                    f"""
                        MATCH (a:`Q-item`)-[r:{pID}]->(b:`Q-item`)
                        WHERE a <> b
                        WITH distinct a,b LIMIT 5000
                        MATCH (a)-[r1]->(mid)-[r2]->(b) 
                        WHERE mid <> a AND mid <> b
                        RETURN a.ITEM as node1, b.ITEM as node2, type(r1) as r1, type(r2) as r2
                    """
                    # distinct a,b only deduplicates when both a and b are the same
                )
                
                
                
                res = twohop_rels.values()
                if not PATH_EVALUATION:
                    for node1, node2, r1, r2 in res:
                        relation_alter_path[pID][(r1, r2)] += 1
                if PATH_EVALUATION:
                    # For each r1, r2 path result of node a, check if it belongs to node a's relation r result
                    # Higher ratio of this count to total r1, r2 path count in eval_res indicates more accurate r1, r2 substitution rule
                    tail_nodes = defaultdict(set)
                    # relation_path_match_counter = defaultdict(int)
                    for node1, node2, r1, r2 in res:
                        relation_alter_path[pID][(r1, r2)] += 1
                        tail_nodes[node1].add(node2)
                    vaild_paths = [path for path, relnum in relation_alter_path[pID].items() if relnum > 100]
                    for r1, r2 in vaild_paths:
                        # Select 1000 samples, check how many b and c don't match, i.e., how many b's are not in c for the same a
                        # When I see a 2-hop path, what's the probability I can replace it with rulehead
                        # Calculate accuracy of 2-hop path replacing rulehead when both rulehead and 2-hop path exist
                        # This probability is equivalent in reverse
                        eval_res = session.run(f"""
                            MATCH (a:`Q-item`)-[r1:{r1}]->(mid)-[r2:{r2}]->(b:`Q-item`)
                            MATCH (a:`Q-item`)-[r:{pID}]->(c:`Q-item`)
                            WHERE a <> b AND a <> c AND a <> mid AND b <> mid
                            RETURN a.ITEM AS node1, b.ITEM as node2, c.ITEM as node3 LIMIT 5000
                        """)
                        eval_results = eval_res.values()
                        b_counter = defaultdict(set)
                        c_counter = defaultdict(set)
                        a_nodes = set()
                        for a_node, b_node, c_node in eval_results:
                            a_nodes.add(a_node)
                            b_counter[a_node].add(b_node)
                            c_counter[a_node].add(c_node)
                        total_match_count = 0
                        total_unmatch_ratio = 0
                        total_count = 0
                        total_head_count = len(a_nodes)
                        for a_node in a_nodes:
                            total_count += len(b_counter[a_node])
                            unmatch_count = 0
                            for b_node in b_counter[a_node]:
                                if b_node not in c_counter[a_node]:
                                    unmatch_count += 1.
                            total_unmatch_ratio += unmatch_count / len(b_counter[a_node])    
                            total_match_count += (len(b_counter[a_node])-unmatch_count)
                            
                        # ratio = total_unmatch_ratio / len(a_nodes)
                        # ratio = relation_path_match_counter[(r1, r2)]/len(eval_results)
                        relation_alter_path_ratio[pID][(r1,r2)] = 1-(total_unmatch_ratio / len(a_nodes)) if len(a_nodes) != 0 else 0
                        relation_alter_path_matches[pID][(r1,r2)] = total_match_count
                        relation_alter_path_stats[pID][(r1,r2)] = {"total_count": total_count, "total_head_count": total_head_count}
                    print(f"processing time of {pID} is {time.time() - start_time}s")
        relation_2hop_path = defaultdict(list)
        for pID in relation_alter_path.keys():
            for (r1, r2), path_count in relation_alter_path[pID].items():
                # if path_count > 100:
                if not PATH_EVALUATION:
                    relation_2hop_path[pID].append((r1,r2,path_count))
                else:
                    if (r1, r2) in relation_alter_path_stats[pID]:
                        total_count = relation_alter_path_stats[pID][(r1, r2)]["total_count"]
                        total_head_count = relation_alter_path_stats[pID][(r1, r2)]["total_head_count"]                        
                        ratio = relation_alter_path_ratio[pID][(r1,r2)]
                        relation_2hop_path[pID].append((r1,r2,path_count, ratio, relation_alter_path_matches[pID][(r1,r2)], total_count, total_head_count))
                    else:
                        relation_2hop_path[pID].append((r1,r2,path_count, 1, -1, -1, -1))
                    
        with open("twohop_rules.json", "w") as fd:
            json.dump(relation_2hop_path, fd)
        print("2 hop done")
    # Three-hop sampling
    # For 3-hop loops, prohibit any step from forming a loop
    if THREE_HOP_CHECK:
        with driver.session(database="neo4j") as session:
            relation_alter_path = defaultdict(lambda: defaultdict(int))
            relation_alter_path_ratio = defaultdict(lambda: defaultdict(int))   
            relation_alter_path_matches = defaultdict(lambda: defaultdict(int))   
            relation_alter_path_stats = defaultdict(lambda: defaultdict(dict))  
            for pID in relation_to_mine:
                start_time = time.time()
                threehop_rels = session.run(f"""
                                    MATCH (a:`Q-item`)-[r:{pID}]->(b:`Q-item`)
                                    WHERE a <> b
                                    WITH distinct a,b LIMIT 2000
                                    MATCH (a:`Q-item`)-[r1]->(mid1)-[r2]->(mid2)-[r3]->(b:`Q-item`)
                                    WHERE mid1 <> b AND mid2 <> b AND mid1 <> mid2
                                    RETURN a.ITEM as node1, b.ITEM as node2, type(r1) as r1, type(r2) as r2, type(r3) as r3
                                """
                                    # RETURN a,r1,mid1,r2,mid2,r3,b
                )
                res = threehop_rels.values()
                if not PATH_EVALUATION:
                    for node1, node2, r1, r2, r3 in res:
                        if r2 in reverse_relation_filtered[r1] or r3 in reverse_relation_filtered[r2]:
                            # Exclude three-hop paths containing inverse relation shortcuts
                            continue
                        relation_alter_path[pID][(r1, r2, r3)] += 1
                else:
                    # For each r1, r2, r3 path result of node a, check if it belongs to node a's relation r result
                    # Higher ratio of this count to total r1, r2, r3 path count in eval_res indicates more accurate substitution rule
                    # tail_nodes = defaultdict(set)
                    # Consider using fetch methods for better efficiency
                    for node1, node2, r1, r2, r3 in res:
                        relation_alter_path[pID][(r1, r2, r3)] += 1
                        # tail_nodes[node1].add(node2)
                    vaild_paths = [path for path, relnum in relation_alter_path[pID].items() if relnum > 100]
                    for r1, r2, r3 in vaild_paths:
                        eval_res = session.run(f"""
                            MATCH (a:`Q-item`)-[r1:{r1}]->(mid1)-[r2:{r2}]->(mid2)-[r3:{r3}]->(b:`Q-item`)
                            MATCH (a:`Q-item`)-[r:{pID}]->(c:`Q-item`)
                            WHERE a <> b AND a <> c AND mid1 <> mid2 AND mid1 <> a AND mid1 <> b AND mid2 <> a AND mid2 <> b
                            RETURN a.ITEM AS node1, b.ITEM as node2, c.ITEM as node3 LIMIT 2000
                        """)
                        # eval_res = session.run(f"""
                        #     MATCH (a:`Q-item`)-[r:{pID}]->(b:`Q-item`)
                        #     WHERE a <> b
                        #     WITH a,b LIMIT 1000
                        #     MATCH (a:`Q-item`)-[r1:{r1}]->(mid1)-[r2:{r2}]->(mid2)-[r3:{r3}]->(c:`Q-item`)
                        #     WHERE mid1 <> c AND mid2 <> c AND mid1 <> mid2
                        #     RETURN c.ITEM as c_node
                        # """)
                        eval_results = eval_res.values()
                        b_counter = defaultdict(set)
                        c_counter = defaultdict(set)
                        a_nodes = set()
                        for a_node, b_node, c_node in eval_results:
                            a_nodes.add(a_node)
                            b_counter[a_node].add(b_node)
                            c_counter[a_node].add(c_node)
                        total_match_count = 0
                        total_unmatch_ratio = 0
                        total_count = 0
                        total_head_count = len(a_nodes)
                        # total_unmatch_ratio: how many tail nodes of rulebody path don't belong to relation r result
                        # total_match_count: how many tail nodes of rulebody path belong to relation r result
                        # total_count: total number of tail nodes of rulebody path
                        # total_head_count: total number of head nodes of rulebody path
                        for a_node in a_nodes:
                            unmatch_count = 0
                            total_count += len(b_counter[a_node])
                            for b_node in b_counter[a_node]:
                                if b_node not in c_counter[a_node]:
                                    unmatch_count += 1.
                            total_unmatch_ratio += unmatch_count / len(b_counter[a_node])    
                            total_match_count += (len(b_counter[a_node])-unmatch_count)
                        # ratio = total_unmatch_ratio / len(a_nodes)
                        # ratio = relation_path_match_counter[(r1, r2)]/len(eval_results)
                        relation_alter_path_matches[pID][(r1,r2, r3)] = total_match_count
                        relation_alter_path_ratio[pID][(r1, r2, r3)] = 1-(total_unmatch_ratio / len(a_nodes)) if len(a_nodes) != 0 else 0
                        relation_alter_path_stats[pID][(r1, r2, r3)] = {"total_count": total_count, "total_head_count": total_head_count}
                        # relation_alter_path_stats[pID][(r1, r2, r3)]["total_head_count"] = total_head_count
                print(f"processing time of {pID} is {time.time() - start_time}s")

        relation_3hop_path = defaultdict(list)
        for pID in relation_alter_path.keys():
            for (r1, r2, r3), path_count in relation_alter_path[pID].items():
                # if path_count > 100:
                if not PATH_EVALUATION:
                    relation_3hop_path[pID].append((r1,r2, r3,path_count))
                else:
                    if (r1,r2, r3) in relation_alter_path_stats[pID]:
                        total_count = relation_alter_path_stats[pID][(r1,r2, r3)]["total_count"]
                        total_head_count = relation_alter_path_stats[pID][(r1,r2, r3)]["total_head_count"] 
                        ratio = relation_alter_path_ratio[pID][(r1,r2, r3)]
                        relation_3hop_path[pID].append((r1,r2, r3,path_count, ratio, relation_alter_path_matches[pID][(r1,r2, r3)], total_count, total_head_count))
                    else:
                        relation_3hop_path[pID].append((r1,r2, r3,path_count, -1, -1, -1, -1))
                    
        with open("threehop_rules.json", "w") as fd:
            json.dump(relation_3hop_path, fd)
    
        # MATCH (b)-[r1]-(a) RETURN type(r1) as r1
    # For each r, whether r1 can always return 
    greeter.close()
    print("all done!")