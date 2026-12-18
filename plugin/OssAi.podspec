require 'json'

package = JSON.parse(File.read(File.join(__dir__, 'package.json')))

# Pod name must be "OssAi": Capacitor's CLI derives it from the npm name "@oss/ai".
Pod::Spec.new do |s|
  s.name = 'OssAi'
  s.version = package['version']
  s.summary = package['description']
  s.license = { :type => 'MIT' }
  s.homepage = 'https://github.com/jatsrahul/open-source-ios-app-ai-engine'
  s.author = 'Open Source App Store'
  s.source = { :git => 'https://github.com/jatsrahul/open-source-ios-app-ai-engine.git', :tag => s.version.to_s }
  s.source_files = 'ios/Sources/**/*.swift'
  # 16.4: the official llama.cpp xcframework is built for iOS 16.4 and binds Accelerate symbols
  # that only exist from 16.4 (cblas_*$NEWLAPACK), so it cannot even load on older iOS.
  s.ios.deployment_target = '16.4'
  s.swift_version = '5.1'
  s.dependency 'Capacitor'
  # Downloaded by scripts/fetch-llama.sh (pinned llama.cpp release) before `cap sync`.
  s.vendored_frameworks = 'ios/Frameworks/llama.xcframework'
  # CocoaPods embeds the dynamic llama.framework in the app but does not link it into this pod's own
  # framework (use_frameworks!), which left every llama_* symbol undefined: link it here.
  s.pod_target_xcconfig = { 'OTHER_LDFLAGS' => '$(inherited) -framework "llama"' }
  s.frameworks = 'Vision', 'ImageIO', 'CryptoKit'
  # Apple Intelligence exists only on iOS 26+: weak-link so the app still launches on 16.4-18.x.
  s.weak_frameworks = 'FoundationModels'
end
