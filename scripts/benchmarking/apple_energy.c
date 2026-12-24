#include <CoreFoundation/CoreFoundation.h>
#include <stdint.h>
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#include <string.h>

extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup,
                                                       uint64_t a, uint64_t b, uint64_t c);
extern void *IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *,
                                        uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(void *, CFMutableDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int);

int telos_energy_joules(double *cpu, double *gpu) {
    static void *sub;
    static CFMutableDictionaryRef selected;
    if (!sub) {
        CFMutableDictionaryRef all = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
        if (!all) return 1;
        sub = IOReportCreateSubscription(NULL, all, &selected, 0, NULL);
        CFRelease(all);
        if (!sub) return 2;
    }
    CFDictionaryRef sample = IOReportCreateSamples(sub, selected, NULL);
    if (!sample) return 3;
    CFArrayRef channels = CFDictionaryGetValue(sample, CFSTR("IOReportChannels"));
    if (!channels) { CFRelease(sample); return 4; }
    *cpu = *gpu = 0;
    int counts = 0;
    for (CFIndex i = 0; i < CFArrayGetCount(channels); i++) {
        CFDictionaryRef item = CFArrayGetValueAtIndex(channels, i);
        CFStringRef name = IOReportChannelGetChannelName(item), unit = IOReportChannelGetUnitLabel(item);
        if (!name || !unit) continue;
        char n[128], u[16];
        if (!CFStringGetCString(name, n, sizeof(n), kCFStringEncodingUTF8) ||
            !CFStringGetCString(unit, u, sizeof(u), kCFStringEncodingUTF8)) continue;
        double scale = !strcmp(u, "nJ") ? 1e-9 : !strcmp(u, "uJ") ? 1e-6 : !strcmp(u, "mJ") ? 1e-3 : 0;
        if (scale == 0) continue;
        double joules = scale * IOReportSimpleGetIntegerValue(item, 0);
        if (!strcmp(n, "CPU Energy")) { *cpu += joules; counts |= 1; }
        if (!strcmp(n, "GPU Energy")) { *gpu += joules; counts |= 2; }
    }
    CFRelease(sample);
    return counts == 3 ? 0 : 5;
}

int telos_process_energy_joules(double *energy) {
    struct rusage_info_v6 usage = {0};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t *)&usage)) return 1;
    *energy = (double)usage.ri_energy_nj * 1e-9;
    return 0;
}
